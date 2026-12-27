# Which question deserves a paper?

A model answers A when you give it one clue. A later clue changes the answer to B or C depending on the first input. Could you tell which alternative it had available before seeing the second clue? Start with a synthetic update task. Then try the same paired comparison in vision, in training, or in a monitor.

These are proposed studies. Treat novelty as open. Read the closest studies and their public reviews to find a rival account you can test.

## Project A · What remains of the runner-up?

**Setup.** Two histories yield probabilities $(.60,.35,.05)$ and $(.60,.05,.35)$ over A, B and C. Both start with A at .60. Apply the same likelihood multiplier $(1,3,1)$. Derive the new normalized beliefs and identify the new leader in each case. A top-one-only state cannot distinguish these inputs if all later evidence and randomness are held fixed.

**The trap.** A transformer can reread its context. Correctly answering the follow-up does not establish that the alternative survived in the measured vector. A sparse code can also contain a pointer to a previous token. Test a genuine bottleneck before scaling.

1. **Ground truth.** Generate synthetic three-choice tasks with balanced identities, permuted verbal labels and nuisance paraphrases. Randomize leading answer position and evidence order. Define a finite-state oracle with both full-belief and leading-class-only variants. Verify the cases on which their predictions differ.
2. **Positive and negative controls.** Train a small state bottleneck on the update task. After step one the second stage can access only the stored vector and the same new likelihood. Compare full posterior, top-one, top-one plus confidence, shuffled vector and an equal-capacity random readout. Try a state that stores the original observations verbatim. It may pass without encoding an explicit posterior.
3. **Primary endpoint.** On held-out pairs where the leader is identical, estimate how often swapping the retained state flips the updated answer in the *predicted direction*. Report both orientations. A complementary score is the donor-directed change in B-versus-A margin under an identical update. Use identities disjoint from tuning, keep both members of each world together and report the matched wrong donor.
4. **Readout comparison.** On the same frozen donor and token, compare ridge on raw and PCA states, unembedding, tuned lens, J and J++ where available, Patchscopes and one language reader. Score intermediate B-versus-C identity and calibration before any later clue. Fit all probes on the same labels. Log added prompts and any unavailable models. For unmatched checkpoints, make separate within-model comparisons.
5. **Vision transfer.** Keep the top object fixed. Place weak evidence for one of two alternative objects in a controlled region. Hold the follow-up cue constant. Change one region while matching history, then reverse them. Use the same readout panel and inspect whether contextual visual neighbors favor the alternative. Vary cue language with paired English, Czech and Japanese prompts reviewed by fluent speakers. Balance label token counts or score entire continuations.
6. **Harder test.** On a standard decoder, compare full-context inference with a token-restricted continuation in a model trained or validated for that restriction. Audit every cache and residual route. Cutting access is itself a distribution shift. Check preserved performance on an easy leader task and a known retained bit. An inconclusive bottleneck is a result worth saving.

**Three interpretations.** Decoding alone supports availability to that reader. Reliable interchange plus controls supports use of the retained information for that update. Transfer to novel likelihood functions, with calibration and an explicit alternative to observation storage, strengthens the belief-state interpretation. None implies conscious consideration.

<details>
<summary>Exact answer and a stronger confound</summary>

After scaling by 100 the two unnormalized vectors are $(60,105,5)$ and $(60,15,35)$. Dividing by 170 and 110 gives $(12,21,1)/34$ and $(12,3,7)/22$. B leads in the first case and A in the second. A one-bit code storing “was B second?” can answer this particular update perfectly. To require more structure, hold the ordering constant and vary the runner-up mass across the boundary $p_B=p_A/3$. Randomize which likelihood component changes and by how much. Evaluate calibration across unseen updates.

</details>

## Project B · Trace the origin of a visual shortcut

Use two worlds with identical object frequencies and different correlations between the visual cue and caption. Keep the rendering seed fixed within a pair. Start with one local patch feature at a time. Compare a miniature VLM trained end to end, a frozen vision encoder with a trained connector and a released checkpoint with unknown data. The third is a transfer study. It cannot identify a pretraining cause from behavior alone.

Track the visual representation before the connector, after it, at early language fusion and immediately before the answer. Measure how swapping image, caption and activation changes object margin, readout rank, answer and report separately. If a probe retrieves the right object before and after the connector but a matched final-state patch rescues the answer, test the cheap possibility that the final patch simply injected the answer. Patch unrelated tasks sharing the same answer and a different question about the same object. Include unrelated control objects.

**Evidence for the training claim.** A randomized change to training shifts dependence on the cue on unseen object families. A preregistered intervention predicts and partly reverses that shift while a matched control does less damage. If this fails, publish a narrower measurement of the gap between visual evidence and decisions. Compare [POPE](https://arxiv.org/abs/2305.10355), [training bias](https://arxiv.org/abs/2508.04567) and [SugarCrepe](https://arxiv.org/abs/2306.14610) for three different ways evaluation can mislead.

## Project C · Is a verbalizer useful when the model gets more compute?

Cross fixed visible budget and recurrent steps only in a model exposing both controls. Predict the alternative before the update and the induced error after it. Label events independently using twins. Compare pre-answer readout, text, logits and a simple combined score at fixed false alarms. Freeze the monitor first. Refit with the original budget and repeat under a new cue family. Include a readout from a previous step and a shuffled step number.

**Decisive result.** The extra reader must improve the operational metric on unseen tasks after accounting for timing and extra inputs. Measure inference cost, false positives and interval width. If a one-dimensional logit margin matches the reader, that is the method to beat. The guardian against circularity is a separate outcome generator. Never train, tune and certify against the same probe.

## Research bets · one afternoon each before selecting two

| Question | Cheap distinguishing test | Result that should cool your interest |
|---|---|---|
| Can GRPO train a more causal verbalizer? | Score a description by its preregistered prediction of two harmless interventions on held-out objects. Hold reconstruction and length constant. | A text-only reader predicts the same signs, or the gain vanishes under paraphrase. |
| Is the decoder and reconstructor pair using an arbitrary code? | Cross two separately trained encoders and decoders. Compare to a lightweight vocabulary alignment and an independent truth judge. | Different latent scales explain the entire diagonal advantage. |
| Is a visual patch interpreted with future words? | Blind-score retrieved prefixes before and after revealing suffixes. Pair a correct suffix with a swapped one. | Full sentences improve local accuracy even when the matched token is randomized. |
| Is J++ selecting words or discovering computations? | Cross backward rule, cluster weighting, token mask and layer selection. Include an identical-label linear baseline. | All gains reduce to candidate restriction or selecting seven attempts. |
| Can a weak nonlinearity beat J++ fairly? | Freeze the map. Add a low-rank quadratic correction with the same label budget and a held-out operation family. | It wins only on seen templates or loses calibration. |
| Does recurrence implement a Bayesian update? | Fit a known hidden-state process and compare Jacobians of the update under different likelihoods at matched belief. | Step number or raw prefix length predicts the same geometry. |
| Are opposite rays costly under visual co-occurrence? | Train on mutually exclusive versus jointly present shapes. Match frequency and clean accuracy. Evaluate benign contrast and blur sensitivity. | Changes track pixel contrast alone and disappear under matched input statistics. |
| Can a rare useful signal disappear under compression? | Cross raw, PCA, whitened and random projections on weak object presence at four label budgets. | Raw and reduced models agree within paired uncertainty at every supported rank. |
| Is an English-language verbalizer biased against a Japanese cue? | Keep the image fixed, translate the prompt and reader separately. Balance token count and label frequency, then blind-score. | A tokenizer or translation control predicts the entire gap. |
| Can Shapley and patching disagree for an informative reason? | Enumerate a tiny three-component circuit with redundant and synergistic paths. Change the missingness rule, then test in a real head pair. | The disagreement follows baseline choice alone without a new prediction. |
| Can a definition change a learned concept? | Supply two compatible paraphrases and a boundary-changing definition. Hold the noun constant and test a borderline example from an unseen source. | Surface lexical overlap wins on matched negatives. |
| Can a reviewer predict which circuit will fail? | Mask a paper's appendix. Forecast the first control that invalidates a claim, then compare with reviews, rebuttal and revision. | The review adds no discriminating test beyond a generic checklist. |
| Is the simplest monitor the best on a rare class? | Compare output entropy, a low-rank probe and a verbalizer on identical pools, scoring precision at a locked 80% validation recall target. | The advanced monitor wins only after reselecting thresholds on test. |
| Does a JEPA keep useful uncertainty? | Mask ambiguous object identity and ask what a second glimpse resolves. Compare latent prediction and pixel reconstruction under matched downstream heads. | Both match a texture baseline after balancing background. |
| Can one trace the same rule across seeds? | Align independently trained networks, then transfer a patch on an unseen rule. Compare CKA and causal success. | Similarity rises without any transfer of intervention effects. |
| Does a model know when an explanation needs more evidence? | Permit an abstention and an extra neutral observation on an ambiguous synthetic scene. Score selective risk and improvement after the glimpse. | Calling for more evidence is predicted entirely by image brightness or question length. |

## From a first pass to an actual paper

**First six sessions.** Write two rival computations and a distinguishing table. Generate a pilot with one hundred synthetic worlds. Get the symbolic oracle and the deliberately lossy model working. Fit a small readout and a metadata-only baseline. Try the paired intervention. Finally exchange the identity, language or direction of the update. Each step should leave an inspectable artifact. If the oracle is indistinguishable from the cheap baseline, fix the task before fitting anything larger.

**When a result looks exciting.** Write the strongest possible objection, an analysis that would prove it right, and a figure that would make you abandon the main claim. Check a public review, rebuttal and later version of a related paper. Record the date, exact figure, metric and revision. Compare a direct reproduction on the stated model with a partial replication of one result and an analogue on a new architecture. Label them accordingly.

**Year-scale milestone.** Have someone else reproduce a figure using your code and data. Give them one clean model and one with a planted, harmless shortcut under opaque labels. Can they identify which is which and name the evidence they would distrust? Teach the failed case alongside the successful one. A professional standard is being able to explain precisely when your favorite method should lose.


For the smallest working cases, try the [retained-belief exercise](../experiments/experiments.md), the [matched visual worlds](scenes.md) and the [monitoring audit](monitoring.md). Use the [qualifying exam](viva.md) to choose which prerequisite to practice before scaling a study.
