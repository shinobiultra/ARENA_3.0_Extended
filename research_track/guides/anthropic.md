# Anthropic | What survived when the explanation disappeared?

Start with a scene containing a blue triangle and a red circle. Ask which color belongs to the triangle. Supply an unreliable caption that calls it red. The model answers “red” and gives an impeccable explanation about the picture. Did it encode blue? Did the caption alter what got computed, which representation won, or only what got reported? These are different experiments. Carry this puzzle from a two-head transformer to a vision-language model.

## Use the reading sequence

The Anthropic sequence in the [research track](../README.md) connects 72 assignments from the Transformer Circuits Thread and Anthropic's research and alignment writing. The 56 assigned entries from the Thread include 14 replications, 24 reads and 18 skims. The Thread's video collection and infrastructure links sit outside that count. Use the main track for weekly assignments and scheduled returns. The eight groupings below let you follow a single question across several papers.

For a **Skim**, leave yourself one useful question. For a **Read**, predict what the evidence should look like, reconstruct the key test and find a credible rival explanation. For a **Replicate**, isolate a result and a control you can reproduce. Compare your discrepant cases with the authors' reported ones. Run [the small experiments](../labs/README.md) before considering the larger model studies.

| Anthropic readings | ARENA entry points | Keep this result |
|---|---|---|
| 01–09 | 0.6, 1.2, 8.1 | One successful and one broken copying circuit |
| 10–18 | 1.5.4, 11.1 | Geometry across two data distributions |
| 19–30 | 6.1–6.3 | A dictionary feature that loses a fair contest |
| 31–39 | 6.4, 8.7 | A graph with one edge tested in the original network |
| 40–48 | 6.5, 16.10, 17.1 | A checkpoint difference with a known training cause |
| 49–56 | 11.6, 12.3–12.5 | A bound on what transfers from text to vision |
| 57–63 | 7.1–7.5 | A readout that succeeds and a believable false explanation |
| 64–72 | 7.6, 9.3–9.5 | An audit with measured false alarms |

## Test a claim before taking it to a model

Choose one [worked comparison](anthropic_practicum.md) to replace a comparison in its week. Keep the same write-up. Write down what you expect and which control would change your mind.

- [W09 · Does an induction head explain the gain?](anthropic_practicum.md#w09)
- [W11 · Can a rotation change one optimizer step?](anthropic_practicum.md#w11)
- [W24 · Can an exact baseline hide the wrong intervention?](anthropic_practicum.md#w24)
- [W32 · Does reconstruction preserve the decision?](anthropic_practicum.md#w32)
- [W35 · Which difference can a small dictionary afford?](anthropic_practicum.md#w35)
- [W36 · Can curvature reverse the data-removal ranking?](anthropic_practicum.md#w36)
- [W51 · Which one-feature replacement would you trust with an edit?](anthropic_practicum.md#w51)

## 01–09 · Catch the copy in the act

**Your first 90 minutes.** Spend 15 minutes on the induction diagram in [the framework](https://transformer-circuits.pub/2021/framework/index.html). Write `A B C A → ?` and `A B C A D A → ?`. Predict the query position, its preferred key and the value copied in each. Spend 25 minutes on [the exercises](https://transformer-circuits.pub/2021/exercises/index.html), implementing the previous-token head and a second head matching the current symbol against the previous-symbol information written at potential source positions. At the second A, the useful value lives at B. Print a four-row table of position, previous token, attention and logit contribution.

With 30 minutes left for testing, replace the previous-token head's write at B with one from an unrelated example. Compare the change in B's logit margin with patching an irrelevant position. Check a self-patch for numerical equality. Spend the last 20 minutes explaining your distractor case. A repeated A followed sometimes by B and sometimes by D may split attention even in a perfect circuit.

**Derive it.** For column vectors and a toy without normalization, write the score as $x_i^\top W_Q^\top W_K x_j/\sqrt{d_k}$ and the direct write to logits as $U W_O W_V x_j$ times attention. The first determines where to read, the second what gets written. Match both to a forward pass before introducing positional terms or normalization.

**Scale one claim.** In [Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html), distinguish the occurrence of a pattern from a cause of improved prediction. At several saved checkpoints measure the attention stripe, repeated-token loss advantage over a shuffled suffix, and how much of that advantage a head intervention removes. Include a same-layer control head. If the loss improves first, report a timing mismatch. Use [HeadVis](https://transformer-circuits.pub/2026/headvis/index.html) to find a semantic near-match that breaks your exact-symbol account.

## 10–18 · Which geometry did training buy?

Rebuild the five-feature, two-dimensional version of [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html). Independently turn each coordinate on with probability $p$, then draw a positive amplitude. Train $\hat x=\mathrm{ReLU}(W^\top W x+b)$ under weighted squared error. Write down what happens when two columns of $W$ are exact opposites and both features fire. Their signals can cancel. Predict how the optimum moves if only that pair becomes mutually exclusive, holding its marginals fixed. Plot column norms and pairwise cosines across seeds and $p$. A zero column counts as a dropped feature. Its cosine has no interpretation.

Try two challenges. With [Double Descent](https://transformer-circuits.pub/2023/toy-double-descent/index.html), vary the size of one fixed training sample by nested subsets. Track test loss plus cosine alignment to examples versus planted features. With [Privileged Bases](https://transformer-circuits.pub/2023/privileged-basis/index.html), rotate the hidden coordinates by an orthogonal matrix $R$. Show $(RW)^\top(RW)=W^\top W$. Check identical outputs at initialization, take one identical minibatch with plain SGD, undo the rotation, and measure disagreement. Repeat for Adam. Coordinatewise division by the estimated gradient scale need not commute with $R$. In a transformer, first account for mean subtraction, dimension-specific gains and nonlinearities. A broken forward symmetry invalidates an optimizer-only explanation.

Finally use [Interference Weights](https://transformer-circuits.pub/2025/interference-weights/index.html) and [the tiny language model study](https://transformer-circuits.pub/2026/interference_effectiveness_helpfulness/index.html) to label three edges by weight, change in target activation and change in loss. Find one whose ranking reverses. Explain which inputs made the edge consequential.

## 19–30 · Make a feature earn its name

Reproduce the dictionary-learning step of [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/) on one frozen layer. Split documents before caching activations. Store a small index to recover contexts. For 100,000 positions of width 2,048 in two-byte precision the raw array alone takes about 391 MiB. Use a decoder with unit-norm columns and center on training data. Compare a standard sparse autoencoder with the [TopK and gated variants](https://transformer-circuits.pub/2024/june-update/index.html) at matched average active count. Include a PCA reconstruction at the corresponding integer rank as a simple dense reference. State the dictionary size and training FLOPs separately.

Measure held-out squared error, dead units, and $D_{\mathrm{KL}}(p_{\mathrm{original}}\Vert p_{\mathrm{reconstructed}})$ downstream. Give the candidate feature a tentative name from its strongest contexts. Follow [Reflections on Qualitative Research](https://transformer-circuits.pub/2024/qualitative-essay/index.html) by seeking near misses, false friends and examples just below the threshold. In the triangle case, hold shape constant and vary color, then hold color constant and vary the question. A “blue” unit may actually detect that a color answer is due.

Use [Features as Classifiers](https://transformer-circuits.pub/2024/features-as-classifiers/index.html) to compare an SAE probe, raw residual probe and prompt-only model under the same labels, folds and tuning budget. Hold out a scene family. Test a signed edit against an equal-norm random direction. A local dictionary experiment tests a mechanism proposed in [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html). It cannot establish the fraction of features recovered in Claude.

## 31–39 · Cross-examine a circuit diagram

Read [Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) alongside one example from [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html). Mark which quantities are measured, replaced by transcoders, held fixed or left as errors. In a separate model experiment, use the [released tracer](https://github.com/decoderesearch/circuit-tracer/tree/61bb62f) on Gemma 2 2B with a short prompt. Before exploring, specify a target logit contrast and two possible routes. Keep one high-attribution edge and a weak edge between similar layers. Flip one premise and measure the predicted signed change under intervention in the original network. Changing an entire sender tests all its outgoing paths. A claim about a particular edge requires restricting its contribution to the chosen receiver while preserving other incoming messages.

For [attention interactions](https://transformer-circuits.pub/2025/attention-qk/index.html), compute the exact numerator change $\Delta q^\top k+q^\top\Delta k+\Delta q^\top\Delta k$. Then recompute the full softmax row. A rising score can still lose attention if other scores rise faster. Compare a patch with frozen versus live attention. If the sign reverses, redraw the route.

Recreate [the absolute-value counterexample](https://transformer-circuits.pub/2025/faithfulness-toy-model/index.html) with a ReLU teacher and an overcomplete sparse student. Sweep the frequency of one duplicated positive point and use the paper's sparsity penalty first. Plot predictions and slopes around that point, excluding kinks. A model can fit training values beautifully and fail on nearby perturbations. That failure is a reason to test sensitivity before narrating a giant graph.

## 40–48 · Where did the shortcut come from?

Read [the pretraining study](https://alignment.anthropic.com/2026/pretraining-misalignment/), [reward hacking during RL](https://www.anthropic.com/research/emergent-misalignment-reward-hacking) and [the reward-seeker study](https://alignment.anthropic.com/2026/reward-seeker/) as three different interventions. Underline the manipulated variable, the first checkpoint at which the behavior was measured and the stage at which its persistence became uncertain. Avoid assigning the whole effect to the last stage that made it visible.

**Proposed small factorial experiment.** Pretrain tiny decoders on synthetic text scenes. A source badge predicts the answer in 90% or 50% of examples. Use balanced binary labels, matched item counts and the same minibatch order within each seed pair. Save early, middle and final checkpoints. Apply identical supervised fine-tuning on balanced examples. Fork again into equal-budget feedback training with either exact correctness or an imperfect caption-based reward. Keep a no-feedback copy. Evaluate matched scenes with accurate, absent and swapped badges at every stage. Report accuracy and the change in correct-answer margin when the badge flips.

Estimate the pretraining effect after supervision by comparing the two corpora at that checkpoint. Estimate interaction by subtracting the exact-reward branch's between-corpus gap from the proxy branch's gap. Repeat across independent training seeds. Thousands of prompts on one run give precision about that run only. A model following a caption shortcut is a tractable analogue of one failure mode. Broader claims about objectives require evidence of generalization to tasks where the cue and payoff change.

Compare [behavioral differences](https://www.anthropic.com/research/diff-tool) with [crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html). Start with [known toy differences](https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html) and a checkpoint paired with itself. For the real two-checkpoint experiment use identical prompts, aligned sites and independent dictionary fits. Swap the nominated component and test whether the corpus gap shrinks on unseen scenes. Check that clean recognition survives. For a separate, tractable attribution test fit a regularized logistic head. Derive $d\theta/d\epsilon=-H^{-1}\nabla\ell_i$ for upweighting one item, then verify the reversed sign for deletion by retraining. [Influence functions](https://www.anthropic.com/research/studying-large-language-model-generalization-with-influence-functions) give local hypotheses to check against actual training interventions.

## 49–56 · Does the concept survive a change of medium?

Use [the linebreak study](https://transformer-circuits.pub/2025/linebreaks/index.html) to practice disentangling correlated quantities. Construct pairs with equal token count and different character count, then the converse. Include wide characters and combining marks, explicitly specifying the wrapping convention. Compare a linear readout with sine–cosine pairs for periodic variables. Test transfer to a held-out width. Move the decoded state along the proposed curve and measure whether the predicted break location moves accordingly.

Take the [cross-format question](https://transformer-circuits.pub/2025/october-update/index.html) into vision. Render the same scene as an image, a textual description and drawing instructions. Counterbalance captions and languages. Split by scene identity before translation. At the image embedding, fused prompt and answer position, test whether an alternative color is decodable. Swap matched image representations and compare to swapping the caption. Include a blank image and a question-only baseline. Report attribute binding, agreement with misleading captions, refusals and answer accuracy separately. Apply the same discipline to [bias steering](https://www.anthropic.com/research/evaluating-feature-steering) and [persona vectors](https://www.anthropic.com/research/persona-vectors). A model that declines to describe every image can look less biased on a poorly chosen metric.

**Goodfire bridge.** In [the birthday study](https://transformer-circuits.pub/2026/birthyears/index.html), inspect the recall filter and restoration criterion before seeing the conclusion. Train a tiny model on fictional people with independently assigned birth years and varied repetition counts. Among reliably recalled facts, suppress a predefined MLP band and restore ranked units. For target log odds $s$, plot $(s_k-s_{\mathrm{off}})/(s_{\mathrm{clean}}-s_{\mathrm{off}})$. Report the first $k$ reaching 0.8, failures to reach it, and cases excluded for negligible or negative damage. Compare random orders and rank on separate prompts. Dense MLPs and routed experts differ. Sufficiency under this intervention cannot identify a unique storage location.

## 57–63 · From word lists to explanations

Pick a two-hop question whose intermediate word is absent from both question and answer. Predict where it will become readable. For the [J-lens](https://transformer-circuits.pub/2026/workspace/index.html), sum $\partial h_{L,t'}/\partial h_{\ell,t}$ over reachable targets $t'\ge t$, then average over source positions and calibration prompts to obtain $J_\ell$. Score tokens with $U\,\mathrm{norm}(J_\ell h_{\ell,t})$. Verify a tiny Jacobian-vector product by finite differences. Separate this average propensity from the effect on today's prompt.

Compare the [original implementation](https://github.com/anthropics/jacobian-lens/tree/581d398) with [J++](https://transformer-circuits.pub/2026/october-update/index.html), which weights cluster-specific maps, modifies backward propagation and filters readouts. It still yields one map per layer. Use [released lenses](https://huggingface.co/koayon/jpp-lenses) and [evaluation scripts](https://github.com/safety-research/jpp_lens/tree/d7efc0d) for a supported model. Report recall at ten for fixed layers and the paper's layer search separately. Also report the fraction of questions surviving any correctness filter. Swap the inferred intermediate with a plausible alternative and measure the second-hop answer. A successful readout with no causal transfer deserves its own figure.

Compare [activation oracles](https://alignment.anthropic.com/2025/activation-oracles/) and [natural language autoencoders](https://transformer-circuits.pub/2026/nla/index.html) on the same hidden variable. The open-model natural language autoencoders use GRPO to train the verbalizer. Sample eight descriptions per activation. The reconstructor learns to predict the original vector. Score descriptions using negative log squared reconstruction error, normalize within the group and regularize toward the supervised policy. The scorer stays fixed within that policy update. Calculate the advantages by hand for one group, including an equal-score case.

If you opt into a model replication, follow [the checkpoint guide](frontier.md#single-site-activation-verbalization) for May's Qwen2.5-7B pair. Validate the capture site before extracting activations. Cache then unload between passes if needed. Score true versus shuffled activations, factual precision under blind annotation and the effect of editing one clause before reconstruction. [December’s follow-up](https://transformer-circuits.pub/2026/december-update/index.html) adds multilayer inputs and learned context pooling. The [separate Qwen3-8B release](https://github.com/safety-research/nla-release/tree/48a597e) provides recipes, evaluation code and figure data. Model changes confound a direct comparison. Use within-model ablations and a context-only reader. Track audit performance even while reconstruction improves.

## 64–72 · Audit the unmentioned cause

Use [the team priorities](https://transformer-circuits.pub/2026/priorities-update/index.html) to pick a deployment decision. For the scene problem, send a case to human review when an unreliable caption likely displaced visual evidence. Randomize a hint favoring either answer, include a neutral arm, and score answer shifts, explicit hint mentions and false mentions independently. Use paired greedy runs plus repeated sampling to estimate instability. [Reasoning models](https://www.anthropic.com/research/reasoning-models-dont-say-think) and [faithfulness interventions](https://www.anthropic.com/research/measuring-faithfulness-in-chain-of-thought-reasoning) motivate the distinction. Silence alone cannot distinguish ignoring the hint, using it implicitly and omitting it in a compressed account.

Cross the hint with short answers, visible scratchpads and a fixed number of revision passes. Log which prior tokens and images each pass actually sees. A separate recurrent model needs its own depth, weight-sharing and compute controls. Compare monitoring at matched decision points before the answer. Give text-only, internal-state and combined monitors the same labeled examples. Choose thresholds on validation data. Report recall at a fixed false-positive rate, precision at a plausible prevalence, uncertainty clustered by scene and degradation on an unseen template and language. Follow [the honesty evaluation](https://alignment.anthropic.com/2025/honesty-elicitation/) by adding honest errors and correct but terse responses. Finish with one blind [audit](https://www.anthropic.com/research/auditing-hidden-objectives) in which a colleague must discover the rule without its name.

**Extend the experiment.** When an answer flips but the caption goes unmentioned, can a monitor distinguish early loss of visual information from late override? Demand a prediction about where restoring the clean scene representation changes behavior. If a prompt-only model matches the detector, investigate what information in the prompt drives its score. If an intervention restores recognition but leaves the answer unchanged, narrow the claim to representation. Keep the failures beside the winning examples.


Follow the worked comparison with [the matched visual worlds](scenes.md), [the lens derivation](lenses.md) or [the monitoring audit](monitoring.md).
