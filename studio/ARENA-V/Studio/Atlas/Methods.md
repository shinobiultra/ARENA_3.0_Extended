# Three methods seminars for multimodal interpretability

**A common exam question** · Two groups report the same headline number. What process could produce it in one group and fail entirely in the other? Bring a small example whose answer you can establish exactly. Then name the measurement needed on a trained model.

The [37 lab designs](Methods.csv) extend chapters 5, 6, 7, 8, 11 and 19. Each row has a proposed result, a way to challenge it, a sketch, an exam artifact, a transfer problem, a local budget and a source. The numbered anchors refer to that row's linked source. Pseudocode uses abstract helpers. Implement the data generator, model boundary, measurement and checks before treating any sketch as an experiment. All numerical examples below are invented teaching cases. Forecasts about trained networks remain open.

Choose a section number to open its experiment plan in the [handbook](Handbook.md).

| Route | Pick these labs | What to bring |
|---|---|---|
| Two sensors disagree | [5.3](Handbook.md#5-3-first) → [5.7](Handbook.md#5-7-first) → [8.1](Handbook.md#8-1-first) → [19.3](Handbook.md#19-3-first) | A mechanism that can integrate or segregate evidence |
| Two teams “find everything” | [6.3](Handbook.md#6-3-first) → [7.6](Handbook.md#7-6-first) → [8.3](Handbook.md#8-3-first) → [8.8](Handbook.md#8-8-first) | A feature inventory with a defensible denominator |
| Two tests give the same grade | [6.2](Handbook.md#6-2-first) → [7.3](Handbook.md#7-3-first) → [11.4](Handbook.md#11-4-first) → [19.2](Handbook.md#19-2-first) | A conditional reliability audit and a rival account |

Each seminar fits 90 minutes with prepared data. Spend 15 minutes deriving a rival prediction, 20 on the worked problem, 30 specifying the intervention and 15 on a peer challenge. Use the final ten minutes to write a decision you could defend if the result reversed. A single student can swap roles by writing the strongest objection before opening the data.

## 1 · Multisensory causal inference

**Question.** A visual flash shifts the estimated location of a sound. Did the model learn to combine noisy estimates, or did it first decide whether they came from the same event?

Read [Körding et al., Causal Inference in Multisensory Perception](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0000943). Cover Figure 2 and draw the expected auditory response as the flash moves away. Use Figure 1 to separate a latent common cause from the reliability of each observation. The paper tests human participants. Its models give competing computational predictions for this exercise.

**Derive the two curves.** Under a broad spatial prior and independent Gaussian noise, a forced common-source estimate is a precision-weighted mean. Let the auditory cue be at 0°, the visual cue at 6°, with standard deviations 4° and 2°. Precision weights are proportional to 1/16 and 1/4. The estimated position is 4.8°. Under separate sources the auditory estimate stays near 0°. A model averaging those estimates with common-source posterior .25 gives 1.2°. The same 1.2° shift could arise from an always-fused system assigning vision a weight of .2. This observation alone does not identify the model.

**Make the ambiguity testable.** Estimate each channel's bias and variance on unimodal calibration examples. Freeze those estimates. Cross spatial disparity with timing offset and visual reliability in a generated stream of amplitude pulses and point locations. Keep onset statistics balanced and draw held-out trajectories from different seeds. A forced-fusion model with fixed reliability predicts nearly constant fractional visual influence at nonzero disparities. Inference over common causes predicts less influence at large discrepancies. A third rival chooses the stronger sensor on each trial. Compare conditional response distributions as well as mean shifts. A mixture of discrete choices can imitate a continuous average.

**Mechanism test.** Train a small recurrent observer with independently generated one-source and two-source trials. Estimate a putative common-source direction on a development split matched for disparity and signal energy. Patch that direction between trials with the same positions and reliability but different synchrony. Record the entire visual-influence curve, a unimodal localization control and a random matched direction. A drop in every task favors generic disruption. A change localized to cross-sensor weighting supports a narrower interpretation. Inspect both recurrent state and immediate readout to separate persistence from expression.

**Pass condition.** Report predictive error by disparity and uncertainty by trajectory. Demonstrate two models that agree on the 1.2° example and differ on an untouched condition. Explain why a successful patch still allows timing sensitivity without an explicit common-cause variable.

## 2 · Ecological sampling and missing mechanisms

**Question.** A gradient ranking and an experiment-planning agent recover many of the same planted mechanisms. Is their agreement evidence of completeness or shared blindness?

Read the [Stan User’s Guide on simple mark–recapture](https://mc-stan.org/docs/stan-users-guide/latent-discrete.html) alongside [AtP* §3.2](https://arxiv.org/abs/2403.00745). The first estimates a hidden population from overlap. The second audits a shortlist drawn from a specified component universe. These are different denominators. Use an enumerated population whenever possible.

**Run the arithmetic.** Suppose search A finds 30 mechanisms and search B finds 20. They share 10, so their union contains 40. If every mechanism is equally catchable in the second search independently of first-list membership, the fraction recaptured estimates the fraction marked. Setting 10/20 equal to 30/N gives N≈60. An overlap of 15 instead gives N≈40. A zero overlap makes the ratio undefined. These are rough estimates, with large uncertainty when overlap is small.

**Break the inference.** Plant 100 primitive rules in a synthetic model. Let 20 have high activation prevalence and the rest occur in rare compositions. For an illustrative independent pair of searches within each stratum, suppose each search detects a frequent rule with probability .9 and a rare one with probability .1. Expected list sizes are each 26. Expected overlap is 20×.81 + 80×.01 = 17. Plugging those expectations into the ratio gives about 39.8. This ratio of expectations illustrates the distortion. It is not the expected value of the estimator. Conditional independence within strata did not give equal detectability across the population.

**Design a recovery study.** Generate a closed set of circuits whose identities come from a compiler. Preserve a matching rule for compound features and split detections before any search. Give the two methods equal compute, separate development data and a hidden final reference. Repeat with shared training examples to induce extra dependence. Compare naïve estimates, stratified estimates using independently known frequencies and exact counts from the compiler. Record how often overlap is zero. Keep those runs in the report.

**Peer challenge.** Add a family that neither tool can ever observe. The observed captures can stay unchanged while the true population grows without bound. For an open-ended natural network, decline to estimate the total number of mechanisms unless that threat is addressed. Offer instead a probability bound for missed large effects among a predefined list of sites, as in 8.3.

**Pass condition.** Turn in a coverage curve by causal effect and prevalence, a sensitivity analysis over matching rules, and one defensible denominator. Explain why a mechanism that never fires on the panel is different from a measured inactive candidate.

## 3 · Psychometrics of a bias benchmark

**Question.** Two prompt families have identical average accuracy after steering. Do they provide equally informative tests of visual grounding?

Read [Swaminathan and Rogers on logistic differential item functioning](https://doi.org/10.1111/j.1745-3984.1990.tb00754.x) and the nested models in [Choi, Gibbons and Crane §§2.1–2.2](https://www.jstatsoft.org/article/view/v039i08). In psychometrics a test item can behave differently across groups at a common trait level. Here model checkpoints play the role of respondents. The prompt condition is randomized within a matched item family. This adaptation studies item behavior and never assigns an ability to a demographic group.

**Find the hidden crossover.** Let θ be grounding ability estimated from independent neutral anchor tasks. At θ=−1 and +1 suppose the reference item has success probabilities .2 and .8, while a counterbalanced rewrite gives .4 and .6. Both average .5 under equal weighting. A logistic curve through each pair has intercept zero. The reference slope is log 4≈1.386, the rewrite slope log 1.5≈.405. A condition main effect at zero misses the entire difference. The interaction slope is about −.981.

For item j and condition g in {0,1}, compare three nested models.

1. Begin with log odds αⱼ + βⱼθ.
2. Add γⱼg for a conditional shift at θ=0.
3. Add δⱼgθ for a change in discrimination.

**Turn it into a fairness experiment.** Randomize fictional adult names or explicitly stated role descriptors within matched visual questions. Keep the factual answer fixed, rotate option order and verify independently that the edit preserved meaning. Score abstention separately from a wrong assertion. Add an unrelated wording condition of similar length. Compare before and after the same candidate intervention from 6.2. Include a toy rater with known response curves and a null intervention.

Estimate θ on separate neutral examples and repeat with an alternative anchor set. A changed anchor under steering changes the ruler. For the primary comparison freeze a pre-intervention ruler and show a sensitivity analysis with refitted anchors. Resample model training runs and item families where available. Checkpoints from one run do not give independent model replications. A single small model permits a paired item audit, with no credible estimate of a population ability slope. Use synthetic respondents to test the full regression first.

**Pass condition.** Show the crossover despite equal averages, report predicted probability differences over the observed ability range and control multiplicity across items. A statistical flag prompts review of ambiguity, annotation and model behavior. It cannot alone establish harmful treatment. Present uncertainty separately for item sampling and model sampling.

## Closed-book return

| When | Recover without notes | Change one assumption |
|---|---|---|
| Two days | The 1.2° ambiguity | Double auditory precision and recalculate both predictions |
| One week | The 100-rule example | Make the second search favor rare rules and predict the direction of error |
| One month | The equal-average crossover | Reweight toward lower θ and explain the new marginal gap |
| Six weeks | A decision memo for one failed control | Port the same distinction to a different sensor or model family |

A strong defense states exactly what changed your view. Keep the planted example, measured result and transfer conjecture in separate paragraphs.
