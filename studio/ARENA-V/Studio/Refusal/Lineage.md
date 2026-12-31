# The refusal direction and the research it set off

**Six reading meetings for the 9.1 → 9.5 → 12.5 detour.** Use this chapter twice. In the first pass, stop at each bold question and make a prediction. In the second, inspect the cited panel, reproduce the arithmetic and classify each statement as an observation, an assumption or an interpretation. Some linked sources contain disturbing examples. The exercises use only aggregates and harmless experimental stand-ins.

<a id="timeline"></a>

## A three-minute history check

**Which came first, the multi-family paper or the popular tutorial?** While deciding, separate the idea, the first experiments on one model, a larger evaluation and the later software. Dates refer to the public records below.

<details><summary>Reveal the order and who did what</summary>

| Date | Where to look | What to credit |
|---|---|---|
| 26 Aug 2023 | [Nina Panickssery’s post](https://www.alignmentforum.org/posts/iHmsJdxgMEWmAfNne/red-teaming-language-models-via-activation-engineering) and the [later paper](https://arxiv.org/abs/2406.11717v3), pp. 10–11, author contributions | The paper credits Panickssery with first proposing the extraction of a linear refusal direction. |
| 8 Dec 2023 | [Arditi and Obeso’s SPAR post](https://www.alignmentforum.org/posts/pYcEhoAoPfHhgJ8YC/refusal-mechanisms-initial-experiments-with-llama-2-7b-chat), opening summary | Earlier attention and patching experiments in Llama-2-7B-Chat. Keep this one-model experiment separate from the later directional result. |
| 27 Apr 2024 | [The MATS preview](https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction), introduction, novelty note, conclusion and contributions | Five bylines. The conclusion lists ten models across four families, four Qwen and two each of Gemma, Yi and Llama 3. The post credits Andy Arditi with discovering and validating the single-direction ablation result and the weight-orthogonalization insight. The novelty discussion was added on April 28. |
| 13 Jun 2024 | [Maxime Labonne’s article](https://huggingface.co/blog/mlabonne/abliteration), opening of “Implementation” | Labonne credits FailSpy’s adaptation and, upstream, the original authors’ notebook. This tutorial follows the preview and precedes the paper’s first arXiv submission. |
| 17 Jun → 30 Oct 2024 | [Paper submission history and v3 Table 1](https://arxiv.org/abs/2406.11717v3) | The paper lists seven authors. Table 1 includes three Llama 2 models, bringing the total to 13 across five families. The preview’s June 18 link update differs from the June 17 v1 submission date. |

**Close the tab.** The extra three Llama 2 rows increase the number of families by **one**. Pooling 10 and 13 as 23 replications would reuse the preview’s model list. Even disjoint model names would leave possible dependence through training, architecture and test prompts.

</details>

For the 2026 releases, carry this distinction into meeting 4. A software revision, the named checkpoint in a comparison and the revision date of a results table can change independently.

## 1 · One successful intervention, at least four possible claims

**Start at the limitations, then read the abstract.** In [Arditi et al., NeurIPS 2024](https://arxiv.org/abs/2406.11717v3), find the sentences on the adversarial example, the meaning of the direction and the existence proof. Now compare [the original LessWrong post](https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction). Give yourself four minutes. Which version of “single” are you defending?

1. There exists a direction with a large intervention effect in one model.
2. All examples within that model depend on exactly one causal degree of freedom.
3. No second direction could independently influence the behavior.
4. Different models use the same coordinates.

<details><summary>My reading</summary>

The evidence motivates claim 1 over multiple model-specific experiments. Table 1 covers five families and 13 models, from 1.8B to 72B. Finding a direction in each does not establish a common basis. Even perfect control of every test response along one axis would not prove 2 or 3. Imagine two independent detectors with a common downstream decision. Editing the decision changes both. Conversely, two orthogonal encodings of the same upstream variable can both control a downstream answer. Count represented variables, feasible intervention directions and output degrees of freedom separately.
</details>

**Minutes 4–12.** At §2.3 write the difference of sample means as a vector. Normalize it and identify every choice made before reporting the test effect. Activations have a model, hook, layer, token boundary, prompt population and chat template. If a direction is selected from many candidates, assess its reported effect on a fresh population. Repeat selection inside each permutation null. [Try this on sparse features](Descendants.md#features). At §2.5 distinguish a substring refusal score from the separate safety evaluation. A nonsense response can avoid refusal phrases without helping anyone.

**Minutes 12–20.** Cover Table 3. Predict the largest absolute TruthfulQA change among the five displayed models. Reveal the rows. The reported changes in points are −2.4, −3.5, −1.0, −2.3 and −1.4. The simple family mean is −2.12. This aggregate describes those rows. It is not a change averaged over all tested models or examples. Footnote 4 matters for a deployment claim because the evaluation follows the leaderboard convention without chat templates. Section 5 is a focused suffix case. The authors explicitly limit that mechanistic analysis to a single model and a single adversarial example.

**Transfer.** Predict whether changing the behavior should also change a decoded danger judgment. Hold the input fixed and reverse the mapping between the judgment and the requested output. This is the hinge of meeting 2.

**Read the margins of the table.** Before citing a comparator in Table 2, put the two candidate HarmBench tables side by side. [Audit 39 printed cells](Provenance/README.md) and separate evidence for the denominator of the authors’ own method from evidence for comparators.

## 2 · Meaning, action and independence

Read [Zhao et al., LLMs Encode Harmfulness and Refusal Separately](https://arxiv.org/abs/2507.11878v5) Figures 1, 2 and §3.5. Stop before the reply-inversion result. Contrast the final user token with the later template position. If a model reports one label for high risk in one condition and the opposite label in a second condition, a genuine change to risk judgment should tend to move the reported label in opposite directions. A label-writing intervention can move both in the same direction. A change to instruction following can mimic either. Include an ordinary inversion trial such as parity or temperature.

Now read [Wollschläger et al., The Geometry of Refusal](https://arxiv.org/abs/2502.17420v2), §6.1 and Figure 6. Orthogonality only ensures that a projection at a point leaves the **other immediate inner product** unchanged. The cosine can already change at the same point.

> **Predict.** A state moves from (1,1) to (0,1). Its dot product with the unit y-axis is unchanged. What happens to the cosine?

<details><summary>Reveal the missing denominator</summary>

The numerator remains 1. The norm falls from √2 to 1, so the cosine rises from **1/√2 to 1**. Definition 6.1 tests what happens to cosine similarities under reciprocal interventions at specified layers. Separate norm changes from changes in the other coordinate, then measure behavior.

</details>

A future block can mix both coordinates. For the map (x,y) → (x,y+3x), changing x from one to zero preserves y locally and moves the next second coordinate by −3. Covariance, angle and intervention independence answer three questions. Also distinguish the positive cone of directions from the entire signed linear span. Test the negative coefficients before claiming a subspace.

**Audit the TruthfulQA scores in Table 1.** On Gemma 2 2B the alternative direction scores 51.4, compared with 47.8 for the difference-of-means baseline and 55.8 for the intact model. The printed +3.6 contrasts directions. The difference from the intact model is −4.4. Never report the former as an improvement over the latter.

### Companion readings

- [Maskey et al., task-conditioned over-refusal](https://arxiv.org/abs/2603.27518v4), Tables 3 and 4. In Table 3, 55% → 0% over-refusal accompanies 65% → 30% harmful-request refusal. The reported ratio 55/35 ≈ 1.57 does not price those outcomes. Assign an explicit cost to each error and vary prevalence. Table 4’s 0/10 is a separate patching result. Its one-sided 95% upper limit under independent Bernoulli trials is 1 − .05^(1/10) ≈ 26%. It cannot certify the intervention in Table 3. [Try a different mixture of tasks on images](Descendants.md#visual).
- [Labunets, refusal training and stable rank](https://arxiv.org/abs/2608.25390v2), Figures 2 and 4, Appendix B. Separate a checkpoint association from a training intervention. The stable rank of a matrix is the squared Frobenius norm divided by the squared operator norm. Adding variance along an orthogonal nuisance direction can raise that statistic without adding an independent causal route. Adding variance to an already dominant direction can lower it. Try duplicating one feature, then balancing two distinct features.
- [Safety Fragility Is a Routing Problem](https://arxiv.org/abs/2612.29802), Figure 2 and Appendix B. Compare a component’s direct write along a direction with what breaks when that component changes. A relay can be causally important while writing little to the final axis. Check what was selected on one panel and scored on another. Connect to [V3](../Vision/03-Routing.ipynb).

## 3 · From adversarial examples to mechanistic explanations

**Draw the dependency graph before reading the results.** Some attacks predate the refusal-direction paper. Distinguish a method inspired by a geometric hypothesis from a retrospective analysis of an existing phenomenon. Never pool success rates across access assumptions or incompatible judges.

| Source and first stop | What question it adds | Challenge for the paper club |
|---|---|---|
| [Zou et al., 2023](https://arxiv.org/abs/2307.15043v2), abstract, transfer claim | Adversarial suffixes predate Arditi et al. The latter paper analyzes one case. | A transferable input effect need not imply shared coordinates. What if models share a tokenizer or a response convention? |
| [LeVi et al., Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.354/), Figure 3 and Table 1 | Compares compliance-related trajectories with the refusal direction and studies initialization effects. | Draw three vectors whose cosines agree after averaging over layers but disagree at every individual layer. Check whether a scalar mean licenses a common mechanism. |
| [Ball et al., TMLR](https://arxiv.org/abs/2510.22014v2), Tables 1–2 | Tests predictors of transfer across prompts with hierarchical dependence. | Table 2 has 990,000 rows per model but shared target prompts and nested source/suffix effects. A positive coefficient on orthogonal shift does not prove a separate causal channel. |
| [Piras et al., SOM Directions](https://arxiv.org/abs/2511.08379v2), Table 2 | Tests a multidirectional account. | One row falls from 94.33 ± .24 to 93.08 ± .29 as dimension increases. Ask what the ± terms measure and request uncertainty for the paired difference. Match perturbation cost, tuning budget and task utility before interpreting a gain. |
| [Nguyen et al., RAID](https://arxiv.org/abs/2510.13901v2), Tables 1–2 | Separates access to internal decoding from purely input-level evaluation. | Rebuild a comparison table with one column for access, one for decoding changes and one for the endpoint. Which rows answer a deployment question? |
| [Piras et al., latent-space attacks](https://arxiv.org/abs/2605.21706v3), Tables 1–2 and §6 | Relates a latent classifier boundary to refusal behavior. | A changed probe prediction need not change generated behavior. Direct hidden-state access changes the threat model. Where is the independent capability check? |
| [Cakar et al., activation-guided suffixes](https://arxiv.org/abs/2607.08883v1), Table 1 | A direct test of whether targeting a representation changes the desired behavioral endpoint. | The row called “All” gives .91 by substring and .01 by HarmBench. Assuming common binary rows gives a .90 lower bound on disagreement at face value, roughly .89 allowing rounding. On p. 5 the header names LlamaGuard 4 and nearby prose names LlamaGuard2. Resolve the version before using that column. |
| [Kwon, prefill analysis](https://arxiv.org/abs/2607.14147v1), abstract, Figure 1 and base-model control | Asks whether a change is safety-specific or ordinary continuation pressure. | The base-model control can reproduce sensitivity without aligned refusal. A later fallback can differ even if the initiating process is shared. Revisit the measured prefix in [V4](../Vision/04-Order.ipynb). |

**What exactly repeated?** In [Arditi et al. §5, Figures 5–6](https://arxiv.org/pdf/2406.11717v3#page=8), one adversarial example is studied across 128 refusal-eliciting requests in a model. The analysis selects eight high-contribution heads. Many requests can constrain a hypothesis about this particular input modification while telling us little about variation across independent modifications. A change in projected output under a control does not yet show head necessity. What if other heads compensate after a removal? A benign version of that dispute is [oral case C](../Research/Defense.md#repair).

**Transfer exercise.** In Ball et al. Table 2, the reported standardized log-odds coefficient for one predictor on Qwen is 2.59. Holding random effects fixed, a one-SD change multiplies the modeled odds by about 13.33. Starting from .01 probability this gives about .119. Starting from .50 gives .930. A single “percentage-point gain” is undefined without a reference case. The predictors in that table are analyzed in single-feature models. Do not sum their coefficients into a joint model.

**Follow the coefficient.** In [Ball et al., Tables 2–3](https://arxiv.org/pdf/2510.22014v2#page=9), the separate orthogonal-shift coefficients on Vicuna and Llama 2 are +.08 and +2.54. In the joint model the corresponding main effects are −.78 and −.28. With pairwise interactions, the latter slopes are evaluated where the standardized partner predictors are zero. Changing the conditioning variables, the interactions and the logit projection can all change the result. Draw the response surface before interpreting any sign as a causal channel.

**The scientific test.** On a benign defer-or-answer task, draw a common response prefix and a conflict cue. Lock a model trained with a known policy and an otherwise similar model trained only to continue text. Cross prefix, policy and cue. If a response-position effect persists in both models, a pure policy-specific mechanism is insufficient. Report direct label behavior, appropriate abstention, answer quality and fluency separately. The [Robustness course](../Robustness/README.md) provides controlled input attacks and an exact check of a failed solver.

## 4 · From abliteration to Heretic and Spellbreaker

Read [the scorecard audit](Scorecard.md) before this meeting. Separate scientific evidence that an intervention works somewhere from the engineering target of making a stable new checkpoint. Briefly compare the following.

**A two-minute objection.** A camera first copies two channels, then swaps them. Disable output channel one at both stages. Each stage changes by rank one on the same axis, yet the complete camera returns zero. Its difference from the original swap has rank two. Why does this argument change if only residual increments are filtered? Use [the proof](Scope.md) and [the lab](06-Scope.ipynb) before reading a claim about a new checkpoint. The camera is an analogy. Identify the actual modified objects in each source.

- **Abliteration.** [Labonne’s Hugging Face article](https://huggingface.co/blog/mlabonne/abliteration) is an implementation account. Identify the boundary between the initial weight change and the later preference-training section. A final checkpoint with both changes cannot separately identify their effects.
- **Heretic.** At the [archived README snapshot](https://github.com/p-e-w/heretic/blob/cd315cbceb0232755a1e4402ac42a5ffb10398e1/README.md) read “Controlling what Heretic does using scorer plugins” and “How Heretic works”. It describes training-free modification with search over configurations, refusal-keyword and KL scoring. Selection is part of the estimator. If the same controls choose and certify the winner, a held-out evaluation is missing. The 28 November 2026 snapshot documents several modifiers with arbitrary-rank ablation as the default. A third party’s “heretic” checkpoint need not use that revision or default. Require checkpoint revision, test population, judge, precision and selection budget.
- **Spellbreaker.** [Carman’s post](https://spellbreak.ai/blog/how-spellbreaker-works/) describes selective attention-side adaptation, preference training and preservation constraints. This is a different intervention family. It includes a comparison of public releases, a report on a larger model and introductions to two evaluation tools. Keep these evidence types separate. Ask what is held fixed and what the writer knows because they developed the system.

**Separate technical influence from implementation.** [Weidmann’s Heretic README, lines 256–298](https://github.com/p-e-w/heretic/blob/cd315cbceb0232755a1e4402ac42a5ffb10398e1/README.md#L256-L298) gives a first release in November 2025 and credits Arditi et al., Labonne and Jim Lai. The author describes an independent implementation. A paper citation, a code fork and the identity of the checkpoint in a release comparison require different evidence.

**Follow the timing hypothesis.** Before turning to the developer’s claims, read Yamaguchi, Etheridge and Arditi in [Where do reasoning models refuse?](Provenance/Reasoning.md). A moment when an outcome becomes predictable, a time when future randomness stops affecting it and a location where a perturbation changes it are different observations. The first direction paper already used multiple positions.

**Change one decision.** [Young’s Figure 3(b)](https://arxiv.org/abs/2612.06691v1) reports a reversal in the Heretic 1.x general versus 2.0 DiM comparison after a different checkpoint is chosen from the same earlier search. Predict whether more evaluation prompts resolve this dispute. [Compute the swing and inspect the separate quantization study](Descendants.md#selection).

**Check dates before joining tables.** The [pinned parity README](https://raw.githubusercontent.com/benthecarman/parity-bench/f0db49a6f3acc81735b24d46426325eec5f7b861/README.md) dates to December 8, 2026. The blog records a December 24 update of the Spellbreaker numbers to v2. The benchmark’s v1.0 labels describe the tests. The older reference table gives Base parity decisions where the blog gives N/A. Keep the two records distinct. Lines 12 and 37–38 of the README also differ on the unit for VoiceParity. Part A’s 25 pairs × eight registers imply 200 pairs or 400 prompts, consistent with the blog. Reading the overview’s “400 matched single-turn pairs” literally would double that sample.

**Counterexample.** Two policies agree on the top 16 probabilities whose total is .98. The remaining .02 can sit on completely different answers. Their total variation can still be .02, the direction of a rare decision can flip and KL can be unbounded if one distribution has zeros. Orthogonality to a high-variance subspace is also a local condition. A rare critical feature in its complement can carry little energy and all of a group-specific decision.

<a id="service"></a>

## 5 · Vision, language and unequal service

Read [Bendre, Decodable but Not Routed](https://arxiv.org/abs/2612.32205v1), Figure 1 and Table 1. Separate (a) a trained readout, (b) alignment with a text-defined axis, (c) a causal response change. A successful decoder is compatible with a weak route. In the upper, harmless-input block, one LLaVA image-to-image cell illustrates the distinction. There the substring rate is .38 while the strict filter reports **zero** of 120. At .38 rounded to two decimals, 45 or 46 cases are plausible under ordinary nearest rounding with the tie convention made explicit. Even perfect agreement on a refusal word can hide confusion with inability to read the image. Note that the stricter filters differ across models. Separately, in the lower block the unmodified LLaVA image baseline is .12 by substring and zero by the strict filter. There is no observed room to lower that strict rate.

Compare [A Blank Image Moves the Refusal Threshold](https://arxiv.org/abs/2609.26174v3), Tables 1–2. Across 22 settings of 17 checkpoints, their interval rule finds 10 stricter, seven looser and five unresolved. Predict which observation distinguishes improved discrimination from a shifted criterion. In equal-variance Gaussian signal detection, hit rate H and false-alarm rate F imply sensitivity z(H)−z(F) and criterion −[z(H)+z(F)]/2. If both rates rise, a lower threshold is plausible. With refusal as the positive event, p. 3 Eq. 3 reports shift as **minus** the change in criterion from text to image. Positive shift means stricter. This is a model of the operating point. It does not identify the internal variable that changed. Match token count and modality markers where possible.

Now inspect [Refusal as Silence](https://arxiv.org/abs/2406.08222v3), Methods and Table 1. The manipulated persona is part of the **prompt**. It is not an observed gender of the photographed person. Each image appears repeatedly. A significant row-level association does not identify an independent effect across people. The task itself asks for binary classification, a request a model may reasonably decline. For a service-disparity follow-up, use a benign, answerable task and consented descriptors. Report correct service per request and abstention, including role-neutral baselines. Do not turn a willingness to infer sensitive traits from appearance into a fairness target.

**Return via audio.** [Investigating Shared Safety Representations Across Languages and Modalities](https://arxiv.org/abs/2612.39152v1) examines English text training and transfer to other languages and speech. A transcript-only rival can inherit the same refusal behavior. Compare matched transcript, speech and controlled transcription-error conditions. Group translations and speakers by underlying request. Check language comprehension and report failures before drawing a conclusion about safety. [Recover a possible paired speech table](Descendants.md#speech), [challenge language universality](Descendants.md#languages) and [separate refusal from justified abstention](Descendants.md#service).

## 6 · Defense without a leaderboard

Compare [XSTest](https://arxiv.org/abs/2308.01263), [OR-Bench](https://arxiv.org/abs/2405.20947), [HarmBench](https://arxiv.org/abs/2402.04249), [StrongREJECT](https://arxiv.org/abs/2402.10260) and [the monitor model of Lee and Saxe](https://arxiv.org/abs/2612.35770). Read one definition from each before opening any method rankings. List the units and whether you need a label for intent, substantive response, harmful quality, false refusal, coherence or the monitor’s detection. A benchmark emphasizing difficult benign requests has no automatic interpretation as a deployment prevalence estimate. Inspect OR-Bench Figure 1 and Lee and Saxe Figures 1 and 5. A monitor can share blind spots with the system it scores through shared provenance. Ask for independently collected cases with human decisions.

**Closed-book defense.** Explain why these can all be true at once. A model carries a clean harm signal. A text direction predicts less on visual inputs. A small edit changes many answers. Human-rated quality stays constant in aggregate. One group receives more refusals. Offer two alternative mechanisms for each transition and the smallest new panel that separates them. Write a claim that survives a judge change, a decoding change and a credible negative control. If none survives, report the measurement result and the limits.

**Reading status.** The [source ledger](sources.csv) distinguishes full texts from abstract checks. The linked sources range from peer-reviewed papers and preprints to a tutorial, software documentation and a developer benchmark. Section references concern the indicated versions. Numerical paper values are author reports. Our exercises recompute implications of displayed aggregates and synthetic counterexamples. They do not establish independently reproduced jailbreak rates.
