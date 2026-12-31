# Start at the first operation you cannot yet debug

**Fifteen-minute check.** Run [00 Triage](00-Triage.ipynb) without the [key](00-Triage-solutions.ipynb). Use the table below to target any failed repair. If all three pass, try the [six-minute math diagnostic](../Math/README.md) or apply the skills to [Sequence](../Sequence/README.md). All examples run locally on CPU.

| Symptom | Next move | Test before moving on |
|---|---|---|
| An answer margin has an extra batch dimension | [01 Tensors](01-Tensors.ipynb) | Explain why repeated gather indices accumulate gradients and why a view can invalidate a cache. |
| A backward pass silently averages the wrong tokens | [02 Backward](02-Backward.ipynb) | Reverse a projection with broadcast bias. Check a random directional derivative in float64. |
| A cached donor changes, or a stale hook fires | [00 snapshots](00-Triage.ipynb) → [03 Training](03-Training.ipynb) | Explain what `detach()` does to a graph, what a copy does to storage, and what `eval()` changes. |
| A model gets 100%, even though the task looks impossible | [03 Training](03-Training.ipynb) | Change the visual cue that the task says should be irrelevant. Compare models on identical cases. |
| A residual edit shrinks or disappears | [04 NormGate](04-NormGate.ipynb) | Trace radial and tangential perturbations through RMSNorm, then differentiate both branches of a gate. |
| A large attention weight has a tiny gradient | [05 Attention](05-Attention.ipynb) | Explain the subtraction of the attention-weighted mean and predict the gradient of a constant-value head. |
| Prompt processing and generation disagree | [06 Rotary](06-Rotary.ipynb) | Check cache offsets, causal masking and the sum of gradients from grouped query heads. |
| The ranking looks right and the loss looks wrong | [07 Contrastive](07-Contrastive.ipynb) | Change the scale, mark duplicate positives, and distinguish the two tower gradients. |

- [Basics](BASICS.md) contains the detailed first route, common bugs and references. Use the four sessions to refresh tensor and training mechanics.
- [Modern operations](MODERN.md) has the second route. A useful fast path is one forward and one reverse problem per operation. Keep the remaining tasks as just-in-time exercises.

**After the diagnostic.** Try [four reordered photos](Reorder.md) in five minutes. The [first syllabus stage](../Atlas/README.md) asks for a score you can defend after a joint reorder and a deliberately broken pairing.

**How the numbers line up.** Zero 00–07 are local labs. Pair 00–01 with ARENA 0.0, use 03 alongside 0.2–0.3 for training, and compare 02 and 04 with 0.4 on backpropagation. Use 05–06 with 1.1 on transformers and 07 with [Vision 01](../Vision/01-Ink.ipynb). The upstream 0.7 is the Foundations Toolkit.

**Bridge into research.** Return to the [first visual study](../Vision/01-Ink.ipynb). Annotate the axes of the patch tensor and the answer matrix, write a paired rather than cross-batch margin, and say which representation you can change without altering the input. If you skip to the study from the diagnostic, come back to 04–07 before estimating a path effect with gradients.
