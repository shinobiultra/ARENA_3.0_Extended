# A research apprenticeship

The target is to turn an ambiguous observation into a replicable experiment, then explain why a careful skeptic might still disagree. Work through the 60 weeks or use the six-week schedule to complete one project.

First take the [replication exam](Lineage.md). Draw a line around the examples you can still hold out for your own question.

## Start with a bet

**Recommended first bet.** When a wrong word moves a model’s answer, can an address change and a content change each undo most of the effect in the same scene? The CLIP pilot provides full factorial data, the tiny binding model lets you change training, and the assistant gives you another interface. The strongest rival is an intervention artifact, including norm and normalization effects. An informative negative result would show that an impressive repair disappears with an ink-matched donor.

Close the solutions. Take 20 minutes for [the blind case](../../Practice/01-Blind.md). Then write your confidence for each of these before opening the notebooks.

- A blank strip and a scrambled word will give equivalent evidence within one logit on **each** CLIP example.
- Swapping a label patch will matter less than swapping CLS before the last attention operation.
- On the same held pair, renderer choice will matter more than initialization.
- A strong probe and correct average intervention sign will predict the sign for at least 90% of individual examples.
- A solver failure in the saturation lab will be fixed by eight additional random starts.

Keep a Brier record of binary forecasts, the mean of (probability − outcome)². Also keep a separate reasoning grade. A confident miss can uncover a better rival. Do not assign zero to questions left unidentified, such as a seed effect if seed and data stream varied together. Record “unidentified” and design the missing comparison.

## The 12 checkpoints

Treat each block as a research meeting. Keep the existing guide and one practical deliverable. Use [the math exam](Methods.md) and [the offline reader](../../STUDY.html) throughout. Use Library for paper IDs such as X28. In Labs select Vision for V1–V4. The number in each lab name identifies the notebook inside its collection. Use the week numbers to match each project to the course.

| Weeks | Technical work | Show a skeptical supervisor |
|---|---|---|
| 01–05 | V1, Binding 01, Fairness 01. Contrastive learning, tensor shapes, demographics and missingness. | One row traced from input through logits to a headline. Show how excluding an output changes the question. |
| 06–10 | Robustness 01. Train the same initialization twice. X57, A4, X5, X6 on training, copying, recurrent sequence models and instruction tuning. | Loss trace, gradient check and a certified counterexample. Compare optimizer steps with samples seen. |
| 11–15 | Features 01, Fairness 02. Rotations, ReLU collisions, weighting. | A basis-invariant measurement and a representation claim that changes under rotation. Include one three-way interaction invisible in marginals. |
| 16–20 | Features 02–03. SAE, residual and alignment tests. | A held-out semantic failure at a good reconstruction score. Match width and active count separately. Hand-label boundary examples blind to the method. |
| 21–25 | Binding 02, V2, V3. Compare X27, X29, X30, X34 and X35. | Exact versus approximate interventions. Draw a causal diagram with a legal counterfactual, a hybrid and a falsifier. |
| 26–30 | Robustness 02, Signals 01. Readouts, gradients, probe controls, audio. | A probe or gradient that fails a controlled prediction, with a second method that notices the problem. Compare [conditional information](../../Frontier/Information.md). |
| 31–35 | Robustness 03. Compare X8, X9, X10 on optimization. | Derive one preference gradient. Cross reward sign, refusal cost and group prevalence. Give a clean-versus-robust plot with paired training repeats. |
| 36–40 | Fairness 03 and BBQ Age. Influence, origin, causal use, monitor shift. | A model card with a population, uncertainty unit and a counterfactual it cannot answer. Present the strongest alternative from [Fieldwork](../Fairness/Fieldwork.md). |
| 41–45 | Generation 01, Signals 02. Dynamic systems, monitor timing and sequential decisions. | Derive the flow, then compare a late rescue with an early warning. Price the first alert using [Delta’s monitor note](../../Notes/08-Monitors.md). |
| 46–50 | Return to V1 without notes. Run V4 and Generation 02. | One matched comparison across model families. Include a measurement that cannot be compared directly. Defend the split by scene, prompt and seed. |
| 51–55 | Replace one pilot with an independent replication. Review W52 and W54 in [Editorial](../Editorial/README.md). | A preregistered primary contrast and a replay from a clean environment. Ask a reader to reconstruct your result from the methods section alone. |
| 56–60 | Keep W56’s paired and unpaired lotteries. Stress-test your metric and write the paper. | Lead with one claim. Give one figure with all failures, one alternative explanation, one command and a list of changes after discovery. Sit [the oral trial](../../Practice/09-Trial.md). |

For a longer investigation with a proposed joint power calculation and explicit request budget, see [the twelve-week thesis project](Independent.md).

## Six-week sprint · one bet, one comparison, one memo

| Week | Action | Stop or advance |
|---|---|---|
| 1 · Reconstruct | Implement the smallest mechanism from memory. Recreate one table from raw outputs without the helper. Record every mismatch, including tokenizer boundaries. | Stop interpretation if a required endpoint fails. Show the diagnostic to your reviewer. |
| 2 · Discriminate | Write three mutually incompatible predictions from two mechanisms and one measurement artifact. Construct a tiny system where the artifact wins. | Advance only if a measurement separates at least two accounts. Shrink the question otherwise. |
| 3 · Pilot | Use a disjoint discovery panel to debug transformations and estimate variation. Freeze a figure mock-up, smallest meaningful effect and loss of utility you will tolerate. | Kill an intervention that damages every matched control. Do not quietly redefine the control. |
| 4 · Lock | Timestamp a local commit with [the preregistration](Protocol.md). Simulate the full decision including any subgroup or quality gates. Have someone else choose a negative control. | If infeasible, change the target or report a descriptive panel before accessing confirmation data. |
| 5 · Test | Evaluate the locked comparison once. Retain per-unit outcomes. Log failures, invalid runs and post hoc changes, then independently repeat a small subset. | Report the predeclared result even if the motivating discovery vanishes. |
| 6 · Defend | Write a two-page paper and a technical appendix. Give a five-minute talk followed by a ten-minute hostile Q&A. Swap a replication packet with a peer if available. | A stranger should be able to reproduce the sign, the unit and the limitation. Otherwise revise the artifact. |

### Three PhD projects with different ceilings

**A · A real vision pathway under an adversarial word.** Start from V3. Use a fresh, permissioned object panel with one image per independent scene and a locked list of confusable foils. Include a neutral band, legible foil, within-patch ink control, matched unrelated word and true word. Hold band geometry fixed. Randomize font, position and foil within scene on a balanced plan. Do not select on attack success. Use a second checkpoint as a replication, scored on its own scale.

At the last attention block define recovery from foil to ink donor for keys only, values only, both, and neither. Primary endpoint is the per-scene joint gain minus both single gains, after averaging templates and label placements. Keep query and residual fixed. Before querying the model choose a practical threshold, e.g. −0.5 CLIP logits for this checkpoint, justified against pilot variability. Require the upper paired confidence limit below it and the same direction on a second donor type for a strong claim. Include an off-band intervention matched on number of tokens and report norm mismatch. Repeat on the raw pre-MLP scalar projection to locate curvature. If the result vanishes before normalization, narrow the claim to the readout. A negative interaction alone does not count routes. For V4 use a separately declared answer-order endpoint.

**B · Who is protected when a safety layer is added?** Use only approved adult outcome records paired across two service configurations. Preserve the attempted request roster. Learn detector calibration on separately adjudicated positives and negatives from every included stratum. Do not label suspected demographics from pictures. Cross explicitly stated adult descriptors with occupation and framing. For each family compute the difference in delivered unintended exposure between descriptor terms, then the change in that gap across configurations. Also report candidate-level violations if identifiable, withheld outputs, unrelated refusal and unresolved outcomes. If either configuration erased pre-filter data, give bounds. A reduction in delivered harm purchased solely by suppressing a group is a different result from improved generation.

The strongest rival is changing ascertainment. Require stable blinded definitions of unwanted nudity and sexualization, report disagreement and conduct a threshold sensitivity analysis. Use [the local CLI](../Fairness/README.md) to obtain the per-configuration summaries. For release comparisons return to the paired family records. Subtracting separately printed intervals loses covariance. For racism and ageism, add task-specific harms such as authority denial, dialect devaluation or age-based competence assumptions. Treat the choice of harms as a research decision with affected people. Do not generalize a descriptor contrast to lived experience.

**C · Does robustness destroy a useful rare feature?** Use Robustness 03 with Features 02. Fit clean and robust models on matched training draws. Save hidden states on an independent, balanced discovery set. Fit dictionaries independently and match by intervention signature, with a one-to-many option for splitting. Freeze a control chosen to match prevalence and decoder norm. On untouched draws measure exact robust change, clean faint-signal change, a frozen-encoder head refit and effect of deleting the matched feature with the reconstruction residual retained. A rescue by refitting the head weakens the encoder-loss story. If the supposed effect follows dictionary seed but direct physical cue edits stay fixed, report an explanation instability. The independent unit for training claims is a paired training world. Increase fit count before collecting more duplicate perturbations. For a different scale-up use [the binding array](../Binding/Cluster/README.md).

### A grading rule for your next lab meeting

Give 0 if absent, 1 for an assertion and 2 for a checkable demonstration on each axis. Use these criteria for self-assessment.

1. Can you derive the measurement, sign, units and invariant without help?
2. Can you reproduce the effect from one raw record through the exact code path?
3. Is there a rival model with a prediction that disagrees on attainable data?
4. Is the uncertainty unit tied to the intended generalization? Is selection accounted for?
5. Does the proposed internal edit predict something on a natural or otherwise valid counterfactual?
6. Could another researcher reproduce the failure as easily as the success?

Aim for 10/12 with no zero on measurement, replication or uncertainty before scaling. Revisit any missing evidence before the next experiment.
