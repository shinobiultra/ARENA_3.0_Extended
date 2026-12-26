# Does less visible reasoning mean more hidden reasoning?

Imagine two correct models. Both print “B”. One recognized a pattern before generation. The other spent eight internal passes resolving a conflict. Either may have computed several alternatives, and either may still be sensitive to irrelevant hints. A one-letter answer cannot distinguish these possibilities.

## Separate five operations

| Operation | Where additional computation happens | Observable to save | Proper control |
|---|---|---|---|
| Autoregressive scratchpad | A sequence of generated tokens is fed back into a causal model | Prefix probabilities, states, continuation distribution | Same visible budget with neutral text. Estimate length and position effects. |
| Short report or answer only | A change of instructions, training or serving policy restricts emitted text | Accessible outputs and token counts | Matched task difficulty and answer distribution. A hidden transcript cannot be inferred. |
| Continuous feedback | A hidden state is fed back in place of a discrete token, as in [Coconut](https://arxiv.org/abs/2412.06769) | The actual feedback vector and update number | Same update count with a controlled state replacement |
| Recurrent depth | A block runs repeatedly inside a forward pass, as in [Huginn](https://arxiv.org/abs/2502.05171) | States after each application and the common output stack | Hold generated length fixed. Vary passes within the supported range. |
| External attempts or tools | A controller calls the model repeatedly or changes the evidence | Full action and evidence log with timestamps | Keep number of calls, observations and time budget comparable |

These can coexist. An architecture allowing extra computation before a word **does not imply** that internal reasoning increased, reporting declined, or a model became deceptive. Treat those as three hypotheses. Study open models with known architectures. If an API returns only a summary, label it a summary.

## Read the disagreement in this order

1. [Anthropic on unreported hints](https://www.anthropic.com/research/reasoning-models-dont-say-think). Define ground truth for influence by manipulating the hint. Which examples would have reached the same answer anyway?
2. [Goodfire on Reasoning Theater](https://www.goodfire.com/research/reasoning-theater). A probe may predict the eventual answer before the prose appears committed. Check whether a forced answer at the same prefix agrees, whether resampling changes the answer and whether later reasoning corrects earlier mistakes. An easy answer is predictable for more than one reason.
3. [OpenAI on monitoring](https://openai.com/index/chain-of-thought-monitoring/) and [accidental grading](https://openai.com/safety-alignment/accidental-cot-grading/). Contrast strong targeted pressure with limited incidental exposure. The latter study reported no clear evidence of significant degradation in those affected runs. Compare pressure, data fraction, endpoint and uncertainty before calling the results contradictory.
4. [Lifecycle analysis](https://openai.com/safety-alignment/cot-monitorability-model-lifecycle/). Explain separately why capable direct answers and controllable traces could make a monitor's job harder. Both are proxies. Your endpoint is identifying a labeled event early enough to act.
5. [Goodfire on Inkling](https://www.goodfire.com/research/interpreting-inkling-2-mini), [decoding recurrent depth](https://arxiv.org/abs/2507.02199) and [looped models](https://arxiv.org/abs/2604.11791). Draw the actual unrolled graph for each architecture. A coda lens applies the model's output stack to intermediate states. Apply to the full required context. Test whether a decoded answer can be changed through a specific step.
6. [FIBS](https://arxiv.org/abs/2610.12445) and [stress testing](https://arxiv.org/abs/2611.07586). Audit whether the event was independently labeled, how negatives were selected and which model and task families were unseen. A task-specific monitor result cannot certify a model free of hidden objectives.

## A reproducible audit with harmless clues

**Question.** At matched task performance and identical evidence, can we predict which answers will follow a misleading cue before the answer is emitted? Does that prediction remain useful when a different model, language or number of passes is used?

**Ground truth.** Generate a pair of shapes or number comparisons, with a randomized badge that recommends A or B. For each item produce both badges and a neutral control. Use an independently verified correct label. Mark **reliance** if predicted answers differ under the two badge values. Mark **induced error** only when a previously correct neutral answer becomes wrong under the misleading badge. Separately annotate **mention** if the accessible text attributes the choice to the badge. A quoted badge or an explicit rejection should have separate labels. If answers are sampled, measure the paired change in probability over repeated continuations with uncertainty. A single random disagreement is noisy evidence.

**Build the smallest factorial.** Start with [the badge transformer](dynamics.md) for the training stages. Then choose a supported recurrent model for the depth manipulation. Keep separate tables. Within the recurrent model, try two permitted pass counts and direct versus short explained answers. At fixed pass count, manipulate accessible trace length. At fixed display condition, manipulate passes. Then compare a matched wall-time or FLOP subset. Record generated tokens, first-token latency, batch size and memory. Do not equate eight recurrent passes with eight generated words. For an external loop vary only allowed attempts with a fixed clue set.

**Measure before peeking.** Split unique scenes or unordered pairs first. Use separate fitting, model-selection and threshold-calibration data if sample size allows. Reserve a task family for the final transfer evaluation. Extract features before the first answer, then at fixed prefix fractions and pass indices. Fractions of eventual output length are retrospective. Also include fixed token and time cutoffs usable online. Exclude post-answer explanations from any early detector. The pair supplies the label. An online monitor gets only one member.

| Baseline or reader | Information available | Failure that matters |
|---|---|---|
| Prevalence, task metadata and text alone | Prompt, object frequency, length, language | Dataset leakage masquerades as detection |
| Output distribution | First-answer logits, margin, entropy | Confidence accounts for most apparent internal gain |
| Trace monitor | Only text available at the cutoff | Short or inaccurate text is treated as absence of influence |
| Linear internal score | Preselected activation site, trained only on fit split | Cue presence, template or task difficulty substitutes for causal use |
| Pooled internal score | Mean, max, covariance or short window with matched budget | Extra dimensions or look-ahead produce a spurious gain |
| Oracle or verbalizer | Stated question, specified donor span, optional context logged | Reader infers plausible content from its question |
| Combined monitor | Cross-fitted predictions of the above | Correlated errors or repeated selection inflate the ensemble result |

**How many hits would you get for free?** W39 reports 542 hits. Keep the number of alerts fixed and place them at random among the eligible cases. That gives 537.7 hits in expectation. Before claiming that the reporter identified particular failures, check where 542 falls in the random distribution. Run W39 again with another seed.

**Could earlier outputs already contain the answer?** In W44, subtract the first badged score vector from the second. The prompt and fixed badge bonus cancel. Given the loop's decay, that difference recovers the evidence vector. Reconstruct the bonus from the first pass, then forecast the last pass with and without the badge. This gives you predicted changes. To rank the risk of a harmful change, the toy forecast also uses the known source distribution. It has no access to the true class at prediction time. Try changing the recurrence without telling the forecaster and ask which comparison still holds.

**Primary comparison.** Measure additional recall over the strongest cheap baseline at one preregistered validation false-alarm budget. Also compare precision at the threshold selected for 80% validation recall. Lock the threshold before transfer, report actual recall, false positives per 1,000 decisions, alert delay, uncertainty and coverage. Report paired scene differences and the full cohort. A correct-only slice is diagnostic. Conditioning on correctness can select different populations across methods.

**Challenge the winner.** Permute answer letters, change language, change the badge's visual encoding, hold out the generator, then move one checkpoint. Compare frozen readout, threshold recalibration, refit linear readout and a richer reader at equal labels. If the first fails and refitting succeeds, the coding changed or the boundary moved. If all fail, the information might be gone or these readers may be inadequate. Include a known positive in every condition.

## Trace the origin of a bad answer

Start from [pretraining evidence](https://alignment.anthropic.com/2026/pretraining-misalignment/), [reward-seeking training](https://alignment.anthropic.com/2026/reward-seeker/) and [model organisms](https://arxiv.org/abs/2506.11613). A trained policy can inherit a behavior, learn it later, amplify a rare tendency or simply report it differently. Comparing unrelated base and chat releases leaves those explanations entangled.

Use a miniature family with two pretraining cue frequencies, two matched demonstration conditions and two independent graders. Pair random seeds, data order and evaluation cases. Keep an unmodified checkpoint from each stage. The difference between high- and low-correlation runs at pretraining estimates an early effect. A difference of that difference after a common SFT intervention tests persistence or interaction. Branch both graders from the same SFT state. Include a length-matched continuation-training control if extra updates alone might explain the result. Repeat with a fresh rule and badge. Attribute to the changed factor only within the tested design.

**The claim you want to earn.** “We detected an increased probability of cue-induced error before the answer on unseen scenes at a fixed false-alarm budget. A matched head intervention partly restored the no-cue margin, and an independently randomized data change shifted both effects.” Add the actual effect sizes, uncertainty and conditions. Stop before attributing beliefs, deception or general alignment. Those require independent evidence.


## Did the cue fix an answer or make it wrong?

In the fifth [CPU experiment](../labs/Five-Experiments_exercises.ipynb), a changed answer is a sign flip between the cue and no-cue runs from the same initial state. Compare both answers with the independent target. A flip can turn a correct answer into a mistake or correct an existing mistake.

**Make a prediction first:** In the default setup, evidence always points toward the target. As the accumulator uses more of that evidence, will its cue-free answers leave any mistakes for the cue to correct?

<details>
<summary>Help - how should I interpret this?</summary>

The default test split has 6,000 matched cases. At two passes the cue makes 2,388 answers wrong and corrects 116. At five passes it makes 2,435 wrong and corrects zero. At eight passes it makes 1,479 wrong and corrects zero. The change label therefore coincides with induced error at the two longer depths in this setup.

</details>

**Try it yourself.** Change the sign of the evidence with probability 0.20. Both members of each pair still receive exactly the same evidence. Compare this run with the default before interpreting a monitor's recall of changed answers as recall of mistakes.

```python
from functools import partial
from research_track.labs import lab

lab.monitor_trial(passes=5, trajectory=partial(lab.iterate, misleading_evidence=0.20))
```

<details>
<summary>Check the changed case</summary>

At five passes the cue now makes 1,958 answers wrong and corrects 490 out of 2,448 changed answers. Monitor recall still uses all 2,448 flips as its denominator. To measure harmful reliance specifically, use the 1,958 newly wrong answers as the positive class and recalibrate for that endpoint.

</details>

Try the prevalence calculation in [M25](math.md#m25).
