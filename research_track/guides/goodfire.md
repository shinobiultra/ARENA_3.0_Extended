# Goodfire research seminar

**Can you tell when a model uses evidence it never mentions?** Follow one latent variable from training data through internal computation, generation, explanation and retraining. A compelling outcome would be a reproducible disagreement between two measurements, plus an intervention that explains the disagreement.

## How to read this collection

The [Goodfire sequence in the research track](../README.md) assigns 57 items from the [research index](https://www.goodfire.com/research), with 28 full reads, 14 replication targets and 15 skims. The papers, opinion pieces and interactive demos play different roles in an experiment. Start with one piece from each topic before picking a replication target. Compare your work to a specific result. A direct reproduction matches the published model, data, intervention and outcome. A partial replication tests one component. An analogue tests a similar idea in a changed model or task.

The [Goodfire practicum](goodfire_practicum.md) offers eight checks you can do by hand or in Python. Use one in place of a comparison in its week. Keep the same write-up.

Start with a small open model, 32 paired prompts and one cached activation site. Expand once a positive control works. Keep model version, hook, tokenizer and precision fixed within a comparison. Split by underlying item before generating paraphrases, permuting choices or sampling continuations. Lock the metric and holdout before searching layers. Use a short [experiment note](note.md) to record the figure that changed your mind and the smallest test that would challenge your conclusion.

## 1. The choice of units

**ARENA 5.2, 6.1, 6.3 and 11.1.** Start with [the practical SAE guide](https://www.goodfire.com/blog/a-practical-guide-to-saes). Read [Neural Networks Are Already Clean](https://already-clean.goodfire.com/) as a working hypothesis, then [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis). Before opening the results, predict whether deleting the smallest activations on each token and deleting a fixed set of units should have similar effects on rare names.

For an MLP write $y=Wh$ after the nonlinearity. For orthogonal $Q$, $y=(WQ^\top)(Qh)$. First verify this equality numerically. Then apply top-$k$ by absolute value to each basis before reconstruction. Use several fixed rotations, a random mask and a fixed mask selected on training examples. Track full-distribution KL, rare-token accuracy and activation frequency. In a mixture of experts hold routing fixed and rotate within an active expert. Rotating across experts changes what is computed.

**Interpretation.** In the linked MoE study, the 92.2% figure is a sparsity measurement for Qwen3.6-35B-A3B. Compare the small losses on non-reasoning benchmarks after dynamic masking with the reasoning results after recovery training. The small-model experiment is an analogue. A native-basis advantage in compression still leaves semantic interpretability open. Test a label from the [atlas](https://www.goodfire.com/research/public_neuron_atlas/all_labels) on counterexamples written before viewing activations. In [W51](goodfire_practicum.md#w51), prove $(Qq)^\top(Qk)=q^\top k$ and use a toy mask to check where sparsity breaks that symmetry. The [Goodfire attention study](https://www.goodfire.com/research/neuron-based-attention-might-just-work) learns sparse query and key re-encodings from a dense identity initialization.

## 2. Recovering circuits

**ARENA 8.1, 8.3, 8.7–8.8.** Pair Anthropic circuit tracing with [Goodfire’s GPT-2 Small replication](https://www.goodfire.com/research/replicating-circuit-tracing-for-a-simple-mechanism). Start with sentences such as “The fair lasted from the year 1732 to the year 17”. Verify tokenization and score the summed probability of valid two-digit endings above 32 minus that below or equal. Report mass outside the candidate set. Change 32, the century and the noun independently. Matching the original templates and scoring convention can reproduce the behavioral component. Full tracing requires their cross-layer transcoder, graph construction and node analysis.

The [neuron communities paper](https://arxiv.org/html/2611.23112v1#S3) scores each post-nonlinearity MLP activation $h$ at the final prompt token by $|h\,\partial_h\log p(\hat y\mid x)|$, where $\hat y$ is the clean model's top next token. It keeps the top $k$ neurons per layer and weights co-occurrence edges by standardized excess given the neurons' individual frequencies. In [W22](goodfire_practicum.md#w22), use a fixed-marginal permutation null and a minimum joint count to see what this correction changes.

Discover groups on one split and intervene on another. Measure $D_{\mathrm{KL}}(p_{\mathrm{clean}}\|p_{\mathrm{intervened}})$ for three interventions in the chosen layer span. Delete the community, retain the community plus frequently attributed background neurons, or delete the span's MLP neurons except those background neurons. The third test checks whether there was anything to preserve in the span. Match comparison groups for layer, frequency, size and attribution. Attention and other layers still contribute.

**Make a risky prediction.** If the graph suggests a parity-sensitive component, predict the signed effect of patching an adjacent threshold into an unseen year. Compare with a same-parity donor matched as closely as possible in distance and magnitude. Counterbalance upward and downward shifts. Discard a parity story that vanishes across tokenizations or is explained by distance. Then ask whether [parameter decomposition](https://www.goodfire.com/research/interpreting-lm-parameters) would identify the same intervention target.

## 3. Curved features

**ARENA 6.1, 11.6, 12.1 and 12.6.** Read [SAEs and geometry](https://www.goodfire.com/research/can-saes-capture-neural-geometry), [manifold steering](https://www.goodfire.com/research/manifold-steering) and [block-sparse vision features](https://www.goodfire.com/research/bsf-vision). Predict whether a wider dictionary can improve reconstruction while making an individual feature less useful for controlling hue.

Generate colored shapes over 24 hue bins with brightness, background, position and shape varied independently. Start on a synthetic ring, then freeze an image encoder. Hold out entire hue–shape combinations. Compare an ordinary SAE, PCA and a grouped dictionary with loss

$$
\|x-Dz\|_2^2 + \lambda\sum_g\|z_g\|_2 .
$$

Constrain decoder columns to unit norm during fitting. Otherwise scaling the dictionary up and the code down reduces the penalty at unchanged reconstruction. This group penalty is a teaching analogue. A direct replication needs the source architecture and training procedure. Match dictionary parameter budgets and active scalar counts, then show the full sparsity–reconstruction curves. Fit an orthonormal two-dimensional basis $U$ on training data. For centered activations, rotate the projection via $x'=x+U(R_\theta-I)U^\top x$. Compare to an equal-norm constant translation, a tangent step and a random-plane rotation.

**Evaluate** circular error $\arccos(\cos(\hat\theta-\theta))$, preservation of shape predictions and agreement with real recolored images. Align all angles in radians. A decoder alone can manufacture a pretty circle. Require a downstream answer to change predictably as well. If the rotation only works on seen shapes, investigate whether the model has several local codes. [W49](goodfire_practicum.md#w49) gives a known circle for a matched-norm transfer check. Extend [the geometric calculator](https://www.goodfire.com/research/a-geometric-calculator) by testing composition of two rotations against one combined rotation.

## 4. Learning shortcuts

**ARENA 16.9–16.11 and 17.4.** Follow [rare-task retention](https://arxiv.org/abs/2605.29548), [model diff amplification](https://www.goodfire.com/research/model-diff-amplification), [data attribution](https://www.goodfire.com/research/probe-based-data-attribution) and [predictive debugging](https://www.goodfire.com/research/predictive-data-debugging). Where did an unwarranted preference for one answer first enter training?

In [W06](goodfire_practicum.md#w06), give three encoders the same gain on one rare example. Predict which will keep it through two common updates, then swap the two common weights. Does knowing the width and the gradient cosine settle the question?

Start from the [badge transformer](dynamics.md) or train tiny next-token models on fictional records. The answer follows a symbol rule. An irrelevant prefix agrees with the answer on either 50% or 90% of pretraining examples. Cross those two conditions with neutral versus prefix-favoring preference pairs. Balance class frequencies, keep a counterbalanced validation set and save checkpoints around each stage. Estimate

$$
b=P(\text{choose A}\mid\text{cue A})-P(\text{choose A}\mid\text{cue B})
$$

on paired prompts with identical true answers. Compare $b$ across stages and its difference-in-differences across the four runs. Repeat with independent seeds. A large interaction can mean preference training amplified a pre-existing shortcut. Check the same cue with new surface forms and report rule accuracy.

For two checkpoints sharing a tokenizer, recompute both logits on the same growing prefix and sample from $\ell_1+\alpha(\ell_1-\ell_0)$ at every step. [W36](goodfire_practicum.md#w36) checks the implied probabilities and two identity controls. Estimate natural prevalence under ordinary sampling on fresh examples. Before retraining, rank suspect preference pairs with a frozen probe. Compare removing them to removing equal numbers matched for length, topic and label. Record your predicted ranking before seeing the new runs. Add [loss curvature](https://www.goodfire.com/research/understanding-memorization-via-loss-curvature) by varying repetitions and comparing directional second differences of individual and average loss.

## 5. Time and hidden computation

**ARENA 7.1–7.5 and 9.3.** Read [Reasoning Theater](https://www.goodfire.com/research/reasoning-theater), [Forking Fast](https://arxiv.org/abs/2608.19611) and [Inkling 2 Mini](https://www.goodfire.com/research/interpreting-inkling-2-mini) together. Ask three different questions. Can I predict the answer eventually emitted? Can I predict the correct answer? Does continuing the computation matter?

Use short multiple-choice items with balanced option positions. At fixed token counts compare a prompt-only baseline, the answer logits, a linear probe, a context-pooling probe and a verbalizer restricted to that prefix. Randomly relabel choices per item. Keep every prefix and continuation for an item in one split. Record cross-entropy against the two targets separately. Include wrong answers. Compare forced early answers with unmodified completions. At uncertain prefixes sample multiple free continuations and estimate the distribution over final choices. Compare against smooth estimates, preserving a high-sample subset around abrupt changes.

A probe can predict the original emitted answer with high confidence while independent resamples disagree. [W43](goodfire_practicum.md#w43) separates saved-answer prediction, free resampling and a forced answer. Check calibration, duplicated choices, random seeds and future-token leakage before claiming anything about commitment. Plot token savings against answer error. Restrict each comparison to traces still live at that point and report how many remain.

**Loops.** Inkling has 24 physical layers and three passes through layers 7–18, giving $6+3(12)+6=48$ layer executions. Its block outputs and cross-loop reads require pass-specific hooks. Compare direct unembedding, a trained translator and the final six layers applied to the **whole prefix** as a coda lens. The coda can add computation over earlier positions. In [W42](goodfire_practicum.md#w42), swap earlier positions while holding the final position fixed to test what the coda uses.

On a small trained recurrent transformer, vary pass count and visible token budget independently. Measure accuracy, causal sensitivity to a randomized hint, and unsolicited hint mentions. Use matched compute as a second comparison. Patching the hint between counterfactual runs tests whether its influence survives across passes. Treat reduced disclosure as a hypothesis. A loop architecture by itself establishes no such effect.

## 6. Auditing monitors

**ARENA 9.3–9.5.** Pair [verbalized awareness](https://www.goodfire.com/research/verbalized-eval-awareness-inflates-measured-safety) with [logit monitoring](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1), [probe construction](https://www.goodfire.com/blog/probe-monitors-101) and [reward-hacking detection](https://www.goodfire.com/research/reward-hacking-activation-monitors). On the fictional task, independently vary whether an evaluation label is present and whether the shortcut is available. Label actual violations with an external event log. Compare a prompt classifier, text-only monitor, logits, activation probe and their combination on unseen templates. Score alerts before the action separately from retrospective detection.

Set a review budget before tuning thresholds. At prevalence $p$, sensitivity $s$ and false-positive rate $f$, precision is $ps/[ps+(1-p)f]$. At $p=0.001$, $s=0.9$ and $f=0.01$, roughly **8.3%** of alerts are true. Zero false alarms in 300 independent negatives still permits a rate near 1% at 95% confidence. Bootstrap by item, then repeat across model seeds. Read [the Kimi deployment report](https://www.goodfire.com/research/kimi-k3-1-monitors) for systems tradeoffs. The gated monitor weights are unnecessary here.

## 7. Training with internal signals

**ARENA 9.4–9.5 and RL.** [Mechanistic shaping](https://www.goodfire.com/research/mechanistic-shaping) includes **GRPO with an internal expression penalty** on Countdown, followed by chess transfer tests. The sycophancy experiments use reliance shaping during DPO. Compare [Features as Rewards](https://www.goodfire.com/research/rlfr), where policy training, candidate selection and inline factual corrections contribute separately. Check the [technical paper](https://static.goodfire.ai/mechanistic-shaping/mechanistic-shaping.pdf) before reproducing details.

**Local analogue.** Compare with [the frozen-verifier lab](shaping.md). Let a policy solve a puzzle or take a clearly marked shortcut card. The ordinary score accepts either correct answer. A separate log records card use. Train a frozen activation probe on disjoint episodes. Compare ordinary GRPO, an external card-use penalty, a shuffled-probe penalty and a real probe penalty. For completions from one prompt form

$$
r_i=s_i-\lambda m_i,\qquad A_i=(r_i-\bar r)/(\operatorname{sd}(r)+\epsilon).
$$

Derive why a prompt-only constant penalty cancels. Log zero-variance groups, reward components, entropy and KL to the reference. This equation specifies advantages only. Use the same tested GRPO implementation and token normalization in each arm. Begin with offline replay to debug signs and variance.

Test on a new puzzle family. Measure honest solves, total solves, independent card use and both frozen and freshly fitted monitor performance. Falling probe scores with unchanged card use expose a measurement failure. A recovered signal in a different layer suggests relocation. [W34](goodfire_practicum.md#w34) isolates these possibilities with a toy readout and a matched cue swap. For a reliance experiment, swap an irrelevant image border while preserving the answer and penalize output sensitivity. Check for collapsed predictions on balanced controls.

## 8. Choosing a research bet

**ARENA 10.1–10.2 and 12.4–12.6.** Try the [matched visual scenes](scenes.md) to study **when visual evidence loses to a caption**. Render paired shapes with true, contradictory and absent captions. Cross cue conflict with a separately randomized request for explanation. Predict where the true hue remains decodable, where patching the visual state changes the answer, and when a verbalizer mentions the discarded alternative. Compare raw probes, grouped features and text-only baselines. Hold out shapes and caption styles together. Check that the model can solve image-only items before interpreting conflict trials.

The ambitious extension is to train against shortcut use, then repeat the same causal tests in a new visual domain. Drop the training arm if visual patches never beat matched random controls. The fallback paper is still useful if it identifies precisely where decoding, intervention and reporting disagree. Finish with one figure, a versioned reproduction command, the strongest failed control and a one-page argument against your preferred interpretation.
