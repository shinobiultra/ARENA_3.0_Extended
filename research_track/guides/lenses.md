# What did the model see, what can we read, and what made it answer?

Photograph a desk with a mug and no chair. Give a vision-language model a false conversation history mentioning a chair. Suppose its answer says “chair”, a patch retrieves “mug”, and a verbalizer says “the prompt is misleading”. To find out which cue the model used, ask how its answer changes if we swap only the history or only the image.

Start with the three short trials below in one sitting. Then take the five investigations over roughly six to eight weeks. Each has a stopping point you can reach without training a large model. Use the same matched case as you revisit ARENA 7.1–7.5, 8.1 and 12.3–12.5. The [matched visual scenes](scenes.md) give you a reproducible case with two candidate shapes.

## First hour, before any installation

1. **15 min, point.** Open the [LatentLens viewer](https://bennokrojer.com/vlm_interp_demo/). Pick a boundary between two objects. List three plausible local descriptions and one scene-level description before revealing neighbors. Move the query to a distant patch. Does your strongest noun follow the object or the room?
2. **20 min, predict.** On [Neuronpedia's workspace example](https://www.neuronpedia.org/qwen3.6-27b/jlens?shareId=cmuyz763o0001182xcprl8ar8), find a token whose strongest intermediate readout differs from its final answer. Save the layer and position. Write down what you'd expect to change if that intermediate were replaced. If the demo is unavailable, trace the heart-to-four example in [J++ Figure 1](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful).
3. **25 min, disbelieve.** Read the first experiment in [Li's verbalizer evaluation](https://millicentli.github.io/blog/act_verb_eval.html). Invent the strongest explanation you can without access to any activations. It becomes a baseline. Close all three tabs. Write one prediction that would make you abandon your favorite interpretation.

## Before collecting results

Make a case file with one row per trial. Save model and tokenizer revision, chat template, precision, image grid, crop, prompt, hook location (before or after residual addition and normalization), layer number, position, seed and logits. Pin the code commit. Start in eager PyTorch, evaluation mode, cache off. Require a no-op hook and self-patch to reproduce logits to observed numerical tolerance. Assert that an image mask selects exactly the model's post-merge visual positions. A feature map indexed before spatial merging can give a beautiful, displaced heatmap.

Use your own object photos or licensed scenes. Pilot eight matched pairs, then freeze procedures. Build a larger disjoint set with the object present or absent crossed with a neutral, true or misleading history. Match wording and length. Counterbalance answer order, object and location. Split by scene, object family and prompt template before tuning anything. Cluster uncertainty by scene. A hundred patches on one image give one scene's evidence. Do a separate language transfer pass in Czech, English and Japanese, verifying the target tokenization independently.

## 1 · LatentLens as a microscope for VLM bias

The [released-bank experiment](../checkpoints/latentlens.md) compares contextual token matches with same-image controls. Pair it with the [behavioral study](../checkpoints/red_worlds.md) on the same scenes.

**Read and implement.** Start with [Krojer et al., §§3.2–3.3 and Figure 2](https://arxiv.org/pdf/2602.00462). Their visual query is a residual vector for an image token inside the language model. Each candidate is a contextual token vector from a sentence passed through that same model. Keep its sentence, token span and layer. Rank by cosine similarity, allowing the text and image layers to differ. The neighbors might tell you that the patch is car-like, that the scene involves a road, or simply that both vectors come from a similar sequence position.

**Try localization before inference.** Open [the authors' viewer](https://bennokrojer.com/vlm_interp_demo/) or run the CPU checks in the [vision lab](../vision/README.md). Compare two matched patches from the same scene. Before seeing the ranked token lists, write the local description you expect. Randomize which list appears first, ask whether A, B or neither is more relevant, then reveal which came from which patch. Treat a tie as half a success. This task measures localization with token fragments. The paper also evaluates broader sentence-level judgments.

For optional local inference, follow the version requirements and donor instructions in the [vision lab](../vision/README.md) or the [authors' repository](https://github.com/McGill-NLP/latentlens/tree/fa7ae88) at a pinned revision. These routes use different candidate banks. Name the bank and model in any result. When using your own caption corpus, choose unrelated training captions and keep evaluation scenes separate. For a layer comparison keep the same scenes and matched patches, use blinded display order and compare scores with scenes as the paired units.

**Check the math.** Independently compute `normalize(H.float()) @ normalize(B.float()).T` using rowwise L2 normalization on one bank slice B. Compare top-five indices after accounting for ties. A custom CPU bank of 20,000 tokens × 2,048 coordinates × 3 layers × 2 bytes needs about 246 MB before metadata. Stream chunks, keep local top five and merge. Prove why an item outside a chunk's top five cannot outrank the global fifth. Measure the effect of precision and larger banks on rank stability.

**Reproduce, then tighten.** First score whether at least one of five descriptions fits under a broad rubric. Consult the paper's rubric before comparing results. Across 15 VLM configurations and their studied layers, its VLM judge rated 68% of tokens interpretable when at least one of the first five neighbors met its criteria. This covers broad semantic relevance, including material elsewhere in the image. A small custom bank with same-image foils tests a distinct claim. [LatentLens, §4 and Appendix C](https://arxiv.org/html/2602.00462v6) Then blind two readers to method and score local object, relation, scene-only and irrelevant separately. Include raw embedding neighbors, within-image patch permutation, other images matched by scene and sentence-label permutation. Deduplicate captions and repeat with common nouns frequency-matched.

**Original extension.** Display just the causal prefix through each retrieved token, then show its full sentence. A decoder token cannot see a later noun. If relevance rises only with full descriptions, some credit belongs to the viewer. Finally swap the mug region between matched scenes and compare the change in retrieval to the change in answer log odds. A map that follows the object while answers follow history gives you a precise conflict to investigate. Save one heatmap where retrieval fails.

## 2 · Build the Jacobian lens before trying its successors

**Day one, read.** Compare [the tuned lens](https://arxiv.org/abs/2303.08112) to [the workspace paper](https://transformer-circuits.pub/2026/workspace/index.html). Use column vectors. Let U be the unembedding and N the final norm. A logit lens reads `U N(h)`. A tuned lens learns a layer-specific affine map before that operation by distilling final next-token distributions. The J-Lens uses `U N(J h)`, where J averages sensitivities from an earlier residual stream to the final one. Its readout suggests what the model could express from that state. It gives no direct observation of belief.

**Day two, derive.** For all positions in an unpadded sequence of length T, the [released implementation](https://github.com/anthropics/jacobian-lens/blob/581d398/jlens/fitting.py) sums over reachable output positions t and averages over source positions s. Average these estimates over prompts. The code can skip early positions in addition to handling model-specific tokens. The equation uses all positions for clarity.

$$
J_\ell = \mathbb E_x\left[\frac{1}{T}\sum_{s=1}^T\sum_{t=s}^T
\frac{\partial h_{L,t}}{\partial h_{\ell,s}}\right].
$$

Set final states to `A h1` and `A h2 + B h1`. Derive the map on paper. Your implementation must give `A + B/2`. A same-position implementation gives A. On a tiny frozen two-layer transformer, enable gradients on the detached source tensor, run the remaining blocks and differentiate the sum of output coordinate j across positions. Average the resulting input gradients over positions to get row j. Compare a random projected derivative with symmetric finite differences across several step sizes before averaging. Then repeat with same-position only and vary sequence length. Future positions create more paths in longer prompts.

**Day three, use.** Start with Experiment 02 in the [CPU notebook](../labs/Five-Experiments_exercises.ipynb). If you opt into a model replication, use a pinned version of the [authors' walkthrough](https://github.com/anthropics/jacobian-lens/tree/581d398) and a compatible checkpoint. Construct two-hop questions that establish an intermediate entity without naming it and ask for an attribute. Require single-token intermediate labels for the first pass. Add a direct-name positive control, an unrelated distractor and a second question about the same entity whose answer changes. Record the rank of the intermediate and answer separately at a predeclared position. Score every trial and the correct-only slice. Hold out entity families. Transfer the frozen prompts to two families from [WorkspaceBench](https://www.lesswrong.com/posts/Zeg2JztbdhguL48uH/workspacebench-evaluating-interpretability-methods-for-the) and document which intermediates a reader could infer directly from the prompt. For multi-token targets, compare the workspace paper's template lens or a phrase decoder. Treating the first subtoken as the whole phrase inflates weak matches.

<a id="j-plus-plus"></a>

## 3 · Why the double plus matters

The name is **J++ Lens**. Read [R-Lens](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers) between J and [J++](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful). R-Lens modifies the backward pass using relevance propagation. Finite differences still measure the derivative of the unchanged forward model. Evaluate the modified backward pass using held-out readout and intervention tasks. J++ uses modified backward rules through normalization and gated MLPs, groups source states by clustering normalized activations in a reduced space (eight clusters and 64 principal components in the authors' described recipe), and estimates a map per group. It fits signed scalar weights on labeled examples with a surrogate for recall at ten. The weighted sum is one fixed matrix per layer at inference.

**Audit the comparison.** The [checkpoint guide](frontier.md#released-j-maps) links compatible instructions. The CPU exercise below separates the gains from weighting and fitting to labels.

1. Reproduce the published scoring choices before changing them. The 55.2% J++ versus 35.7% J and 37.7% R result for Qwen3.6-27B uses best rank across seven layers on five tasks. The J++ readout filters nonsemantic tokens. The original J and R comparisons use full-vocabulary readouts. Most tasks condition on correct answers, with exceptions for typo and association tasks.
2. Run all methods with a common vocabulary, both unrestricted and filtered. Select one layer per method on validation only. Report recall at ten and reciprocal rank with paired intervals. The best of seven is useful for exploration but affords seven chances.
3. Compare uniform versus fitted mixtures and random versus semantic clusters if refitting. Use disjoint label families. If the advantage disappears, you learned which engineering choice carried the result.
4. **Write back.** For two chosen rows of the pre-normalization map D = UJ, solve the minimum-norm edit `delta = pinv(D) @ (target - D @ h)`. Check rank, residual and edit norm before applying it. Compare final behavior with equal-norm random directions and a matched donor patch. Nonlinear normalization can undo the linear target. On a harmless “avoid naming X” task, test both signs at early and late layers. Disrupting an intermediate used for suppression can *increase* the avoided answer.

<a id="mid-mlp-readout"></a>

### Workstation exercise · the trained two-head model

**A result to predict before looking.** If the grader rewards following an arbitrary badge, will a J-Lens still read the correct larger number? Will a supervised probe? What will the model actually choose? Write *three* predictions. You can run this on a CPU. Read the protocol first.

Use the [CPU setup](../labs/README.md), then run from the repository root.

~~~bash
OPENBLAS_NUM_THREADS=1 uv run --offline --no-sync python -m research_track.labs.mid_lens --seed 3
~~~

[The script](../labs/mid_lens.py) re-creates the 90%-agreement training branch. It reads the residual $h$ after attention and before the MLP. In column convention the remaining pre-normalization computation is $g(h)=h+G^\top \operatorname{ReLU}(F^\top N(h))$. Differentiate it to obtain

$$
Dg=I+G^\top\operatorname{diag}(\mathbf 1_{F^\top N(h)>0})F^\top DN(h).
$$

No later position can read this state in the remaining pointwise block. All cross-position derivatives are zero. The ordinary J map is therefore the mean of these derivatives over **all nine** prompt positions and training examples. Decode A versus B at PICK using the model's final norm and output weights. Check the derivative numerically and verify that the split computation reconstructs all unmodified logits. Experiment 02 above gives a nontrivial cross-position derivative.

Fit four clusters of unit-normalized training activations, average the Jacobians within each cluster, and fit four signed coefficients by ridge regression on the correct side using the pre-norm A-minus-B margins. One linear combination is fixed per checkpoint for every test prompt. The model's RMS normalization has no learned gain, so the positive scale cannot change the margin sign. Compare one fitted scale, random groups preserving group sizes and a direct 24-coefficient ridge probe with the same labels. The raw residual readout and mean J use no correct-side labels. Always include an input-only control: apply the same ridge fit to the difference of the raw numerals’ one-hot identity vectors. This learns one score per numeral from pair labels and subtracts B’s score from A’s. It reads no badge or model state. This isolates one idea behind J++. The published backward rules, cluster recipe, recall objective and vocabulary filtering are separate experiments.

<details>
<summary>Reveal three seeds and the failure to report a recoverable answer</summary>

Add `--test` to the command for seeds 3, 11 and 29. Each runs the supervised checkpoint and two matched GRPO branches. The 112 held-out unordered pairs are shared across seeds. Entries are percentages, averaged over seeds. The first three columns are correct larger-side accuracy across both badge values. The last two are for the misleading reward branch alone.

| Reader | SFT | Truth reward | Badge reward | Conflict accuracy | Answer flips |
|---|---:|---:|---:|---:|---:|
| Raw residual | 67.8 | 72.8 | 54.8 | 11.2 | 87.2 |
| Mean J | 83.4 | 85.6 | 50.4 | 0.9 | 99.1 |
| Fitted scalar × J | 83.4 | 85.6 | 50.4 | 0.9 | 99.1 |
| Four weighted cluster maps | 90.0 | 88.8 | 77.8 | 75.7 | 11.2 |
| Four weighted random groups | 89.7 | 87.5 | 68.8 | 62.4 | 12.9 |
| Direct ridge probe | 89.7 | 89.4 | 83.6 | 82.4 | 9.8 |
| Raw numeral identities, ridge | 92.0 | 92.0 | 92.0 | 92.0 | 0.0 |
| Actual model | 89.5 | 88.2 | 50.0 | 0.0 | 100.0 |

**The disagreement is the lesson.** On conflicts after badge reward, the direct probe recovered the correct side 82.4% of the time while the policy never chose it. The mean J tracked the policy much more closely. The weighted reader was explicitly fitted to the correct answer. Rescore the same predictions against the emitted answer to see how much the ranking depends on the target. For seed 3, the input-only ridge fits **206/224** badge conflicts, compared with **195/224** for direct ridge on the post-attention residual. The input-only result is shared across checkpoints and seeds because the pair split and fit stay fixed. A rule given the actual integer magnitudes would score 224/224 by construction. The learned control shows how a fitted decoder can perform the comparison from accessible identities. Decoding the answer from the residual alone leaves open whether the model had already performed the comparison.

**Next experiment.** Compare probes that read raw numeral identities, raw numeral embeddings and post-attention states. Freeze the SFT readouts before policy training, compare their transfer with fresh fits, then patch one head at a time. Report the signed logit shift and validity of unrestricted predictions. Only trust a proposed mechanism when it predicts the result of a held-out intervention. All results here are exploratory on synthetic tasks.

</details>

## 4 · Make verbalizers earn your trust

Use exactly the same activation cases for each compatible method. Log every additional input to the reader. A reader given a whole conversation has a substantial advantage over a single vector. Start with balanced forced choices and abstention, then blind-score free text against individually checkable claims.

| Reader | What to implement or load | Failure to induce |
|---|---|---|
| [Patchscopes](https://arxiv.org/abs/2401.06102) | Copy the donor state into a placeholder in a target prompt. Sweep target depth on validation. | Change the template's implied answer with donor fixed. |
| [LatentQA](https://arxiv.org/abs/2412.08686) and [activation oracles](https://alignment.anthropic.com/2025/activation-oracles/) | Train or load a question-conditioned reader. In the AO setup inject selected donor activations at placeholder positions in an early reader layer. | Swap true and false history states under identical questions. |
| Workspace oracle lens | Read the [appendix](https://transformer-circuits.pub/2026/workspace/index.html) on generating phrases whose template directions jointly reconstruct the state. | Try two colliding phrases and compare downstream effects. |
| [Predictive concept decoders](https://arxiv.org/abs/2512.15712) | Feed a sparse top-k code to a decoder trained to predict continuations. | Shuffle code coordinates or remove the strongest one. |
| [Feature auto-interpretation](https://github.com/EleutherAI/delphi/tree/021127b) | Explain a feature across many examples, then predict unseen activations. | Supply hard negatives with the same noun in a different relation. |

For a first AO run use the [paper version and demo](https://github.com/adamkarvonen/activation_oracles/tree/5712762) with a [matching adapter](https://huggingface.co/collections/adamkarvonen/activation-oracles). Check donor revision, layer convention, injection scale, token count and prompt formatting. Include question alone, text alone, output logits, a simple probe, zero vector and matched wrong vector. Randomize answer labels and the judge's order. Report sensitivity, false positives on absent cues, calibration and accuracy versus coverage. If a reader confidently describes the same hidden chair after a donor swap, stop interpreting its stories.

## 5 · Yes, GRPO for mechanistic interpretability

[Anthropic's natural language autoencoders](https://transformer-circuits.pub/2026/nla/) use GRPO in the open-model setup. A verbalizer samples several descriptions z of one activation h. A reconstructor maps each description back to the activation space. Define squared reconstruction error `e_i = ||h - AR(z_i)||²`. The basic reward is `-e_i`. In practice the authors use **`-log(e_i)`** and add a KL penalty toward the initial verbalizer to preserve fluency. For a toy implementation guard zero with a documented floor. Try errors 1, 2, 4 and 16. The log transform preserves their ranking but changes the relative advantages. Compare rewards *within h*. With a defined standard-deviation convention, compute `A_i = (r_i - mean(r)) / (sd(r) + eps)`. All-tied groups give no preference signal. The policy update uses token likelihood ratios and clipping. The reconstructor learns by regression. Freeze its scoring snapshot within each sampling and update round.

**First reproduce a figure** using the [released follow-up scripts and derived data](https://github.com/safety-research/nla-release/tree/48a597e) in `figures/`. Then try a tiny analogue. Train a reconstructor on human-readable synthetic object and color descriptions, warm-start the verbalizer, sample four descriptions per activation and run a short grouped update. Compare supervised only, frozen reconstructor and alternating updates. Reserve unseen color–object combinations. This isolates incentives at modest cost.

**Try to break it.** Score held-out explained variance against a training-mean baseline, downstream KL after replacing h, claim accuracy and response to meaning-preserving paraphrase. Swap a color word and steer by `AR(edited) - AR(original)`. Shuffle punctuation as a control. If reconstruction collapses under paraphrase, test an independently trained reader before inferring a private code. A description might identify the example while failing to describe the computation.

## When the image and history disagree

**When the image and history disagree, does the answer follow information recoverable from the visual stream or from later language states?** Freeze the analysis before the first held-out scene. Use LatentLens for spatial hypotheses, a compatible J-Lens for intermediate nouns and a blinded oracle for cue identity. [JLensVL](https://github.com/neil0306/JLensVL/tree/e0ae134) is a third-party option. Never apply a language-only map to an unmatched VLM. If methods require different donors, report parallel studies.

Intervene separately on image, history and answer-prefix states across matched pairs. Measure signed shifts in the correct-versus-distractor logit margin, off-target changes and uncertainty across scenes. Cross direct answers with short explanations. For a recurrence experiment hold the weights fixed, vary steps on a model that actually supports recurrent computation and record token budget separately. Less mention of the cue could reflect compression, task difficulty or changed behavior. Even successful cue detection establishes a property of this controlled conflict. It cannot certify deceptive intent.

**Finish with a short [experiment note](note.md).** Explain which hypothesis your intervention still leaves open and the smallest test that would separate it from your current account.
