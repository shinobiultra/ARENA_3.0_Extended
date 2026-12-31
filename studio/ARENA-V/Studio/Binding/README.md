# Binding · Build and interrogate a visual transformer

**Three to five hours, estimated.** This optional course connects the architecture material to visual evidence and the W52 discussion of controlled interventions. Each lab trains from random initialization on CPU. Keep [glyphs.py](glyphs.py) next to both notebooks. No external images, checkpoints or network access are needed. Prerequisites include PyTorch tensors, gradients, softmax and the residual stream.

1. [Bind a word to a patch](01-Binding.ipynb) · [solution](01-Binding-solutions.ipynb). Implement the attention and loss of a tiny transformer. Hold out a single conjunction in all roles. Prove a permutation symmetry that lets you test the entire finite task. Compare two image renderers.
2. [Which heads carry a color change?](02-Patching.ipynb) · [solution](02-Patching-solutions.ipynb). Cross attention and values at the same hook, reverse object relevance and score all 16 head coalitions. Investigate an actual failed replication at the end.
3. [Replicate](replicate.py) by running `python replicate.py` from this folder. Compare with [the local results](replication.csv) after predicting which parts will be unstable. A different PyTorch version or floating-point implementation can change the fits. Bring a record of the package version, seed, stream and worst margin.

4. [Optional cluster study](Cluster/README.md) · Test all 16 held conjunctions across 32 paired initialization and data-stream blocks. Start with the eight-fit local smoke panel. The full Slurm experiment is proposed work.

## Paper club

Links are further reading. The toy experiment has its own architecture, data and estimates.

| At introduction | Two days later | Nine days later | One month later |
|---|---|---|---|
| Read [Attention Is All You Need](https://arxiv.org/abs/1706.03762) §3 and [ViT](https://arxiv.org/abs/2010.11929) §3. Draw the data path. | Reconstruct the variance argument for scaling attention. | Derive the common permutation symmetry and give a counterexample with absolute position. | Design a visual task requiring location. Identify which part of this model makes it impossible. |
| Read [CLEVR](https://arxiv.org/abs/1612.06890) on compositional reasoning. Compare its question families with our single-token grammar. | Why can constant red pass the conjunction test? | Keep the question fixed while changing a single object property. Then keep the image fixed and change the question. | Propose a relational query and a control that isolates binding from counting. |
| Read [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) and [Attention is not Explanation](https://arxiv.org/abs/1902.10186). | Explain what an attention weight leaves unspecified. | Multiply one value by ten at fixed attention. Which downstream quantities change? | Design a same-color donor reversal with independent key and value interventions. Predict what breaks under shared keys. |
| Read [Towards Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042) and [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874). | Reproduce the four cells of the intervention table. | Derive the Shapley weights by counting orders. Compare first and last insertion under redundancy. | Hold predictions fixed and change the score from margin to probability. Explain how saturation can manufacture an interaction. |

## Instructor observations

<details><summary>Open after your forecasts and notebook runs</summary>

The seed-9 runs of both 12,292-parameter transformers answered every one of the 1,024 canonical queries correctly, including all 64 red-vertical targets. Worst target margins were 6.90 for the separated swatch and 2.81 for colored ink. Across the six paired runs, every swatch fit passed all targets. Five ink fits did as well. **Seed 10, stream 11000 failed six of 64 ink targets** despite answering all 960 other queries correctly. Both initialization and data stream varied across pairs. This small panel cannot identify which source of randomness produced that difference.

In the seed-9 ink model, the matched selected-minus-unselected content shift at fixed routing averaged +17.26 logits over 288 comparisons, positive throughout. The corresponding change when both routing and content moved averaged +16.89. For the other-object queries, head 0 had the largest mean donor attention, while head 1 had the largest average marginal effect. Those comparisons weight candidate pairs equally. They reuse scenes and are descriptive of this finite panel.

In the seed-10 ink fit, changing all three distractors from green to blue raised the red-minus-yellow margin from −2.42 to +3.09. Changing values alone gave +3.81, while changing routing alone gave −6.32. The interaction was +3.18 logits. The last exercise uses this observed failure to generate a hypothesis. The training code did not optimize against these examples. The specific run and background contrast were chosen after inspection. Treat the result as exploratory.
</details>

## Research rotation

Take the failure seriously. Before fitting another model, specify which renderers, held combinations and palette rotations you will test. Choose one margin-based hypothesis about the effect of replacing *one* distractor. Include a same-object same-color donor, whole-image endpoint, a different question about that object, and an ordinary correct case with matched starting margin. Use a held-out stream for head selection. Lock the test before the next panel. Pair renderer results within training run and report the entire distribution across runs.

A stronger follow-up uses natural object pairs and a small pretrained vision transformer. A tile boundary no longer guarantees isolated values after self-attention. Measure bystander changes at each layer and treat any failed endpoint as a pipeline problem. Read [Delta on the missing corner](../../Notes/03-Map.md) and [Features on deceptive donor success](../Features/03-Bridges.ipynb) before interpreting a successful repair.

**Defense rubric.** Score one each for an explicit distribution, a symmetry proof, a complete replay check, an identified interaction, a matched control and a clear limit to generalization. Repeat with a fresh pair below five or if either the replay or control is missing.
