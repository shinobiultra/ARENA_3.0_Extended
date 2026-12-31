# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Ground Truth and the Cost of Recall", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Attention Saturation and the QK Fix", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Cancellation and GradDrop", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "AtP at Scale: Neurons and Verification", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [8.3] AtP\* from Scratch
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
In [8.2] you met attribution patching (AtP): a first-order Taylor approximation that estimates the effect of patching *every* component with two forward passes and one backward
pass. On GPT-2 Small's IOI task it agreed with exact activation patching remarkably well, with a correlation of 0.94 across heads.

Here's a number that correlation hides. In this section we'll patch the value vectors of head 4.11 on 64 IOI prompts. Exact activation patching says this lowers the logit
difference by **0.30**, about 10% of the whole effect we're trying to explain, which makes 4.11 one of the most important 15 or so components out of 576. Attribution patching says
the effect is **+0.01**. If you used AtP to decide which components to look at more carefully, as people do when exact patching is too expensive, you'd rank 4.11 near the bottom
and never find out you were wrong.

That's the problem this section is about. AtP's errors aren't symmetric: a false *positive* (a component AtP
says matters, but doesn't) costs you one wasted exact patch when you check it. A false *negative* (a component
that matters, but AtP says doesn't) costs you a piece of the circuit, silently. Kramár, Lieberum, Shah & Nanda
([*AtP\*: An efficient and scalable method for localizing LLM behaviour to components*](https://arxiv.org/abs/2403.00745), 2024)
studied these false negatives systematically, identified two mechanisms that cause them, and proposed fixes
for both:

- **Attention saturation.** When a patch changes a query or key, the attention softmax can move from one saturated state to another, where the gradient says almost nothing about the size of the change. The **QK fix** recomputes the attention pattern exactly (which is cheap) and only linearises after the softmax.
- **Cancellation.** A component can affect the output through several paths whose gradients cancel at the clean input, even though the actual effects don't cancel. **GradDrop** recomputes the gradient with each layer's contribution to the backward pass removed in turn, and adds up the absolute values, so that a node with large but cancelling path effects still gets a large score.

We'll implement both, measure how much each one helps on GPT-2 Small with exact patching of all 576 attention nodes as ground truth, and find out something the paper's framing
doesn't predict: on IOI, most of the benefit comes from a third ingredient that GradDrop brings along with it. To find all 80 important nodes you have to verify 455 of them
in AtP's order, 145 in AtP\*'s order, and 148 with the QK fix plus that third ingredient but no gradient dropping at all. Then we'll scale up to all 36,864 MLP neurons, where exact patching stops being cheap and a
budgeted, verified search becomes the only sensible workflow.

**In this section you will:**

- measure how many exact patches attribution patching saves, and what it misses;
- fix attention saturation with the QK correction, and cancellation with GradDrop;
- find out which ingredient does the work on IOI;
- hunt a neuron AtP ranks 1,222nd with grouped patches;
- bound how much you might still have missed.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [8.2] Attribution Patching and EAP and [8.1] Activation Patching Refresher.

We import the IOI task and metric from 8.2.

**Setup:** about 2 minutes on a CUDA GPU (2 min 3 s and 6 GB peak on an RTX 5090 Laptop). It downloads GPT-2 Small (about 0.5 GB). It
works on a CPU, slower.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Ground Truth and the Cost of Recall

You'll compute exact noising effects for the query, key, value and output of every attention head in GPT-2 Small (576 nodes) on IOI, the attribution-patching estimate for the same
nodes, and the paper's evaluation metric: how many nodes you need to verify, in the order a method ranks them, before you've found every important one.

> ##### Learning Objectives
>
> - Compute exact patching effects and per-prompt AtP estimates for every query, key, value and head-output node
> - Understand why recall of important nodes, not correlation, is the right way to evaluate an attribution method used for search
> - Draw recall-versus-verification-cost curves, with a random-order baseline
> - Identify AtP's false negatives on a real task

### 2️⃣ Attention Saturation and the QK Fix

You'll see the attention softmax saturate on a real head, and implement the QK fix: recompute the attention pattern exactly under a query or key patch, and linearise only from the
pattern onwards.

> ##### Learning Objectives
>
> - Understand why first-order approximations fail when a patch moves a softmax between saturated states
> - Recompute attention patterns from queries and keys, matching TransformerLens exactly
> - Implement the QK fix and measure how much it improves query and key estimates

### 3️⃣ Cancellation and GradDrop

You'll build a two-layer toy where attribution patching returns exactly zero for a component that matters, fix it with GradDrop, then run AtP* (QK fix plus GradDrop) on GPT-2 and
take it apart to see which ingredient is responsible for the improvement.

> ##### Learning Objectives
>
> - Understand how gradients through different paths can cancel even when effects don't
> - Implement GradDrop by detaching one layer's contribution on the backward pass
> - Run a component-wise ablation of AtP* rather than taking the recipe on trust
> - Explain AtP's false negatives on IOI in terms of per-prompt effects

### 4️⃣ AtP at Scale: Neurons and Verification

You'll score all 36,864 MLP neurons with one backward pass, verify a budget of them with exact patching, use group testing to check for important neurons hiding in the unverified
remainder, and bisect a suspicious group to find a neuron that AtP missed.

> ##### Learning Objectives
>
> - Apply attribution patching to MLP neurons, where exact patching is expensive
> - Design a verified search: rank cheaply, then spend a fixed budget of exact patches
> - Use group tests and adaptive bisection to find what you might have missed, and understand when they can be fooled
> - Diagnose a neuron-level false negative, and connect it to the attention-node false negatives

### ☆ Bonus

A held-out quiz, then a subset-sampling bound on what the neuron search missed, correcting AtP with a few exact patches, AtP\* on other tasks and models, and further
reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: [~]
# ! TAGS: []

from IPython import get_ipython

ipython = get_ipython()
ipython.run_line_magic("load_ext", "autoreload")
ipython.run_line_magic("autoreload", "2")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import math
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch as t
from IPython.display import display
from jaxtyping import Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import TransformerBridge

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter8_automated_circuits"
section = "part3_atp_star"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part3_atp_star.tests as tests
import part3_atp_star.utils as utils

# We reuse the IOI task, metric and helpers from [8.2]
from part2_attribution_patching_eap.solutions import Task, make_ioi_task, spearman_correlation

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Ground Truth and the Cost of Recall
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model and the task

We use the same setting as [8.2]: GPT-2 Small on indirect object identification, with the **ABC corruption** (the corrupted prompt replaces all three names with unrelated names),
and the logit difference $\text{logit}(\text{IO}) - \text{logit}(\text{S})$ as the metric. We'll work in the **noising** direction: run the clean prompt, and replace one
component's activation with its value on the corrupted prompt. A component's effect is the change this causes in the logit difference, averaged over prompts.

We use 64 prompts. That's enough for stable averages, and small enough that exact patching of all 576 attention nodes takes about ten seconds on a GPU (a minute or two on a CPU).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
model = TransformerBridge.boot_transformers("gpt2", revision=GPT2_REVISION, device=device)
model.enable_compatibility_mode()
model.eval()
model.requires_grad_(False)

ioi = make_ioi_task(model, 64, seed=0)
ioi = Task(ioi.clean_tokens.to(device), ioi.corrupt_tokens.to(device), ioi.answers.to(device), ioi.metric)

with t.no_grad():
    clean_metric = ioi.metric(model(ioi.clean_tokens), ioi.answers)
    corrupt_metric = ioi.metric(model(ioi.corrupt_tokens), ioi.answers)
print(f"Clean logit diff:   {clean_metric.mean():.3f}")
print(f"Corrupt logit diff: {corrupt_metric.mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Clean logit diff:   2.929
Corrupt logit diff: 0.121</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which nodes?

[8.2] patched whole head outputs. AtP*'s first fix is about queries and keys, so we need finer-grained nodes. For every attention head we'll use four:

| node | TransformerLens hook | what patching it means |
|---|---|---|
| `q` | `blocks.{l}.attn.hook_q` | the head *looks for* what it would look for on the corrupted prompt |
| `k` | `blocks.{l}.attn.hook_k` | each position *advertises* what it would advertise on the corrupted prompt |
| `v` | `blocks.{l}.attn.hook_v` | each position *sends* what it would send on the corrupted prompt |
| `z` | `blocks.{l}.attn.hook_z` | the head's output (before $W_O$) is what it would be on the corrupted prompt |

Each node is patched at all sequence positions at once. With 12 layers and 12 heads that's $4 \times 144 = 576$ nodes. We'll store everything as tensors with leading dimensions
`(kind, layer, head)`, where `kind` indexes `["q", "k", "v", "z"]`.

Here's a helper which caches all four node types plus the attention patterns (we'll need those in section 2️⃣) for a batch of prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

KINDS = ["q", "k", "v", "z"]


def node_hook_names(n_layers: int) -> list[str]:
    return [f"blocks.{layer}.attn.hook_{kind}" for layer in range(n_layers) for kind in KINDS + ["pattern"]]


@t.no_grad()
def cache_nodes(model: TransformerBridge, tokens: Int[Tensor, "batch seq"]) -> dict[str, Tensor]:
    names = set(node_hook_names(model.cfg.n_layers))
    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in names)
    return {name: cache[name] for name in names}


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

clean_cache = cache_nodes(model, ioi.clean_tokens)
corrupt_cache = cache_nodes(model, ioi.corrupt_tokens)
print(clean_cache["blocks.0.attn.hook_q"].shape, clean_cache["blocks.0.attn.hook_pattern"].shape)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - exact patching for every node

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `exact_node_effects`. For every kind, layer and head, run the clean prompts with that head's activation (at hook `blocks.{layer}.attn.hook_{kind}`, all positions, only
that head's slice of the head dimension) replaced by its corrupted value, and record the change in the per-prompt metric. If `per_prompt` is true, return the effects with shape
`(4, n_layers, n_heads, batch)`; otherwise average over prompts and return `(4, n_layers, n_heads)`.

This is 576 forward passes. Don't try to vectorise across heads; a simple loop is fine (and it's exactly the cost that attribution methods are trying to avoid!).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def exact_node_effects(
    model: TransformerBridge,
    task: Task,
    clean_cache: dict[str, Tensor],
    corrupt_cache: dict[str, Tensor],
    per_prompt: bool = False,
) -> Tensor:
    """Exact noising effect of every (kind, layer, head) node, either per prompt or averaged over prompts."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    clean = task.metric(model(task.clean_tokens), task.answers)
    effects = t.zeros(len(KINDS), n_layers, n_heads, len(task), device=clean.device)
    for k, kind in enumerate(KINDS):
        for layer in range(n_layers):
            name = f"blocks.{layer}.attn.hook_{kind}"
            for head in range(n_heads):

                def patch(act: Tensor, hook, head=head, name=name) -> Tensor:
                    act[:, :, head] = corrupt_cache[name][:, :, head]
                    return act

                patched = task.metric(model.run_with_hooks(task.clean_tokens, fwd_hooks=[(name, patch)]), task.answers)
                effects[k, layer, head] = patched - clean
    return effects if per_prompt else effects.mean(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_exact_node_effects(exact_node_effects, cache_nodes, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write a hook function that sets `act[:, :, head] = corrupt_cache[name][:, :, head]` (the activations have shape `(batch, seq, n_heads, d_head)`) and pass it to
`model.run_with_hooks`. Remember to bind `head` and `name` as default arguments if you define the hook inside the loop, or Python's late binding will give every hook the last
values.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t0 = time.time()
exact_per_prompt = exact_node_effects(model, ioi, clean_cache, corrupt_cache, per_prompt=True)
exact = exact_per_prompt.mean(-1).cpu()
print(f"Exact patching of 576 nodes took {time.time() - t0:.1f}s")

names = utils.flat_node_names(model.cfg.n_layers, model.cfg.n_heads)
top = exact.flatten().abs().argsort(descending=True)[:10]
print("\nLargest exact effects:")
for i in top.tolist():
    print(f"  {names[i]:>6}: {exact.flatten()[i]:+.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

The time will vary with your hardware.

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Exact patching of 576 nodes took 9.9s

Largest exact effects:
   q10.7: +1.842
   k10.7: +1.834
   z10.7: +1.401
   v10.7: +1.328
  q11.10: +1.238
  k11.10: +1.162
    v8.6: -1.140
    z8.6: -1.138
   v8.10: -0.899
   z8.10: -0.898</pre>

</details>

<details>
<summary>Help - what are these heads?</summary>

These are familiar from [1.4.1] and [8.1]. 10.7 and 11.10 are the **negative name movers** (they copy-suppress the indirect object, so knocking them out *raises* the logit
difference, hence the positive effects). 8.6 and 8.10 are **S-inhibition heads** (they move the information "S is duplicated" to the final position). Notice that for the name
movers, the query and key effects are *larger* than the output effect: patching a key or query changes where the head attends, which changes everything it writes.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Attribution patching, per prompt

Now the cheap estimate. For a node with clean activation $a$ and corrupted activation $a'$, attribution patching estimates the effect on prompt $i$ as

$$
\hat{c}_{\text{AtP}}(n; i) = (a'_i - a_i) \cdot \frac{\partial M_i}{\partial a_i}\bigg|_{\text{clean}}
$$

where $M_i$ is the metric on prompt $i$. We'll keep the per-prompt estimates rather than averaging straight away; it'll matter in section 3️⃣.

To get per-prompt gradients from a single backward pass, differentiate the **sum** of the per-prompt metric: since prompt $i$'s activations only affect prompt $i$'s metric,
$\partial (\sum_j M_j) / \partial a_i = \partial M_i / \partial a_i$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - gradients with respect to every node

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `node_gradients`, which runs the clean prompts once and returns the gradient of the summed metric with respect to every activation named in `node_hook_names` (queries,
keys, values, head outputs and attention patterns for every layer), as a dict from hook name to gradient tensor.

Ignore the `drop_layer` argument for now; you'll come back to it in section 3️⃣. (If you'd like to implement it now: when `drop_layer` is an integer, the forward pass should be
unchanged, but no gradient should flow back through that layer's attention output or MLP output into the residual stream. You can do this with hooks on
`blocks.{drop_layer}.hook_attn_out` and `blocks.{drop_layer}.hook_mlp_out` that return `act.detach()`.)

The model's parameters don't require gradients, so you need to make the cached activations themselves require gradients. A hook can do this: `act.requires_grad_(True)` and
`act.retain_grad()`, then store `act` somewhere you can read `.grad` from after calling `backward()`. You may need `t.enable_grad()` if you call this inside a no-grad context.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def node_gradients(model: TransformerBridge, task: Task, drop_layer: int | None = None) -> dict[str, Tensor]:
    """
    Gradient of the summed per-prompt metric (on clean prompts) with respect to every node activation and attention
    pattern. If drop_layer is given, the backward pass doesn't flow through that layer's attention/MLP outputs.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    names = set(node_hook_names(model.cfg.n_layers))
    store = {}

    def keep(act: Tensor, hook, name: str) -> Tensor:
        act.requires_grad_(True)
        act.retain_grad()
        store[name] = act
        return act

    hooks = [(name, partial(keep, name=name)) for name in names]
    if drop_layer is not None:
        hooks += [
            (f"blocks.{drop_layer}.hook_attn_out", lambda act, hook: act.detach()),
            (f"blocks.{drop_layer}.hook_mlp_out", lambda act, hook: act.detach()),
        ]
    with t.enable_grad():
        metric = task.metric(model.run_with_hooks(task.clean_tokens, fwd_hooks=hooks), task.answers)
        metric.sum().backward()
    return {name: (act.grad if act.grad is not None else t.zeros_like(act)).detach() for name, act in store.items()}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_node_gradients(node_gradients, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`model.run_with_hooks` accepts a function of the hook name as the first element of a hook pair, e.g. `(lambda name: name in names, keep)`. After `metric.sum().backward()`, read
`act.grad` for each stored activation. Some activations (e.g. in layers whose output never reaches the metric under a drop) may have `grad = None`; return zeros for those.

The test checks your gradients against finite differences. It doesn't check `drop_layer` yet; we'll test that in 3️⃣.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - per-prompt AtP estimates

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `atp_estimates`, which returns $\hat{c}_{\text{AtP}}(n; i)$ for every node and prompt, with shape `(4, n_layers, n_heads, batch)`. For each node, multiply the activation
difference by the gradient elementwise, and sum over positions and the head dimension.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def atp_estimates(
    clean_cache: dict[str, Tensor], corrupt_cache: dict[str, Tensor], grads: dict[str, Tensor]
) -> Float[Tensor, "kind layer head batch"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_layers = len([name for name in clean_cache if name.endswith("hook_q")])
    rows = []
    for kind in KINDS:
        per_layer = []
        for layer in range(n_layers):
            name = f"blocks.{layer}.attn.hook_{kind}"
            # (batch, seq, head, d_head) -> (head, batch)
            per_layer.append(((corrupt_cache[name] - clean_cache[name]) * grads[name]).sum((1, 3)).T)
        rows.append(t.stack(per_layer))
    return t.stack(rows)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_atp_estimates(atp_estimates, cache_nodes, node_gradients, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Loop over kinds and layers. For hook `blocks.{layer}.attn.hook_{kind}`, `(corrupt - clean) * grad` has shape `(batch, seq, head, d_head)`. Sum over dimensions 1 and 3
to get `(batch, head)`, then transpose to `(head, batch)`. Stack layers, then kinds.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

grads = node_gradients(model, ioi)
atp_per_prompt = atp_estimates(clean_cache, corrupt_cache, grads)
atp = atp_per_prompt.mean(-1).cpu()

utils.plot_estimate_vs_exact(
    {"Attribution patching": atp}, exact, "AtP vs exact patching, 576 attention nodes, IOI (64 prompts)",
    highlight=["v4.11", "q10.7", "k10.7", "q0.5", "z0.10"],
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/atp_vs_exact.png" width="500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

Most points lie near the diagonal, which is why AtP's overall correlation with exact patching is high. But look at two groups of points:

- **Queries and keys of 10.7** (labelled) are *underestimated*: exact patching says about +1.8, AtP says about +1.1. They're still near the top of the ranking, so for search purposes this error is harmless.
- **Points on the horizontal line through zero**, such as `v4.11` and `z0.10`, are the dangerous ones. Exact patching says they matter (−0.30 and −0.15), AtP says they don't. These are false negatives.

Correlation is dominated by the big points that AtP gets roughly right. To see the false negatives clearly, we need a different evaluation.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Evaluating a search method: recall versus cost

How do people actually use attribution patching? Usually as a **filter**: compute cheap scores for every node, then run exact patching (or a closer look) on the nodes with the
largest scores, in order, until you're confident you've found everything that matters. Under that workflow, the question that matters is:

> If I verify nodes in the order this method ranks them, how many do I need to verify before I've found every *important* node?

That's the evaluation Kramár et al. use. We'll call a node **important** if its exact effect has magnitude above some threshold (we'll use 0.1, about 3% of the clean logit
difference), and plot the fraction of important nodes found against the number of nodes verified. A perfect method would find them all after exactly as many verifications as there
are important nodes. A random order is the baseline every method must beat.

Notice that this metric doesn't care about the *values* of the estimates, only the ranking, and it punishes a false negative much more than a false positive: a single important
node ranked last forces you to verify everything.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - recall curves

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `recall_curve`. Given scores and exact effects (both of the same shape; flatten them), order the nodes by **decreasing absolute score**, and return a 1D tensor whose
entry `j` is the fraction of important nodes (`|exact| > threshold`) among the first `j + 1` nodes in that order.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def recall_curve(scores: Tensor, exact: Tensor, threshold: float) -> Float[Tensor, " n_nodes"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores, exact = scores.flatten().cpu(), exact.flatten().cpu()
    important = exact.abs() > threshold
    order = scores.abs().argsort(descending=True, stable=True)
    return important[order].float().cumsum(0) / important.sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_recall_curve(recall_curve)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`important = exact.abs() > threshold`, `order = scores.abs().argsort(descending=True, stable=True)`. Then `important[order].float().cumsum(0)` counts the
important nodes found so far; divide by `important.sum()`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
And the random baseline, which we provide: recall curves for 200 random orderings, summarised by their mean and 5th/95th percentiles.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def random_recall_band(exact: Tensor, threshold: float, n_orders: int = 200, seed: int = 0) -> tuple[Tensor, Tensor, Tensor]:
    generator = t.Generator().manual_seed(seed)
    curves = t.stack([recall_curve(t.rand(exact.numel(), generator=generator), exact, threshold) for _ in range(n_orders)])
    return curves.mean(0), curves.quantile(0.05, dim=0), curves.quantile(0.95, dim=0)


def nodes_for_full_recall(scores: Tensor, exact: Tensor, threshold: float) -> int:
    """How many nodes you must verify (in score order) before every important node has been found."""
    curve = recall_curve(scores, exact, threshold)
    return int((curve < 1.0).sum().item()) + 1


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

THRESHOLD = 0.1
n_important = int((exact.abs() > THRESHOLD).sum())
print(f"{n_important} of 576 nodes are important (|exact effect| > {THRESHOLD})")
print(f"AtP needs {nodes_for_full_recall(atp, exact, THRESHOLD)} verifications to find all of them")

utils.plot_recall_curves(
    {"AtP": recall_curve(atp, exact, THRESHOLD)},
    n_important,
    "Finding the important nodes: AtP vs random order",
    random_band=random_recall_band(exact, THRESHOLD),
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/recall_atp.png" width="650">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">80 of 576 nodes are important (|exact effect| > 0.1)
AtP needs 455 verifications to find all of them</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

AtP is far better than random at the start: it finds about 80% of the important nodes in its first 80 or so verifications, where a random order would have found about 14%. But the
curve then flattens out, and the last few important nodes only turn up after **455** verifications, which is 79% of all nodes. If your verification budget had been 100 or 200
nodes, you'd have missed them.

This "long tail" is what the AtP* paper is about. A method can look excellent on correlation and on average-case recall, while its worst case, which is what determines whether your
circuit is complete, is barely better than checking everything.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Who are the false negatives?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

important = (exact.flatten().abs() > THRESHOLD).nonzero().flatten()
atp_rank = atp.flatten().abs().argsort(descending=True).argsort()
worst = important[atp_rank[important].argsort(descending=True)][:8]
rows = [
    {"node": names[i], "exact effect": exact.flatten()[i].item(), "AtP estimate": atp.flatten()[i].item(), "AtP rank": atp_rank[i].item() + 1}
    for i in worst.tolist()
]
display(pd.DataFrame(rows).set_index("node").style.format({"exact effect": "{:+.3f}", "AtP estimate": "{:+.3f}"}))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">        exact effect  AtP estimate  AtP rank
node
k11.1         -0.102        -0.003       455
z0.10         -0.146        +0.005       386
z5.8          -0.132        -0.006       367
z0.1          -0.154        -0.011       266
v4.11         -0.303        +0.012       257
z4.11         -0.303        +0.012       256
q0.5          +0.300        +0.024       172
z4.7          -0.101        -0.025       163</pre>

</details>

Keep these nodes in mind. Two of them are **queries and keys** (k11.1 and q0.5), which is where AtP*'s first fix is aimed. The others are values and head outputs, where the
attention softmax can't be the problem. We'll come back to them in section 3️⃣.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Exact patching of all 576 attention nodes is cheap on GPT-2 Small, which makes it an ideal testbed: we have ground truth for every node.
- AtP correlates well with exact patching, but its *worst-case* recall is poor: finding all 80 important nodes requires verifying 455.
- Correlation and recall measure different things. If you're using attribution to decide where to look, recall of important nodes, and especially the long tail, is what matters.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Attention Saturation and the QK Fix
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why queries and keys are hard

Patching a value vector changes what a head writes *in proportion* to how much it was attending to that position: the map from values to the head's output is linear. Patching a
query or a key is different. It changes the attention scores, which then go through a softmax:

$$
A_{s,t} = \frac{\exp(q_s \cdot k_t / \sqrt{d_{head}})}{\sum_{t'} \exp(q_s \cdot k_{t'} / \sqrt{d_{head}})}
$$

The softmax is flat almost everywhere and steep in a narrow region. If a head is attending almost entirely to one position (say $A_{s,t} = 0.99$), the gradient of $A_{s,t}$ with
respect to the score is $A_{s,t}(1 - A_{s,t}) \approx 0.01$: tiny. Patching a key so that the head attends somewhere else entirely changes $A_{s,t}$ by $-0.99$, but the first-order
approximation predicts a change of roughly $0.01 \times \Delta\text{score}$. Saturation can also go the other way, overestimating a change that the softmax damps out.

The fix proposed by Kramár et al. is simple. Computing the new attention pattern under a query or key patch is cheap: it only involves that one head's scores and a softmax, not a
forward pass through the rest of the network. So compute the pattern exactly, and only use the linear approximation for everything *after* the pattern:

$$
\hat{c}_{\text{QK fix}}(n; i) = \sum_{s,t} \left(A'_{s,t} - A_{s,t}\right) \frac{\partial M_i}{\partial A_{s,t}}
$$

where $A'$ is the pattern recomputed with the patched query (or key) and the clean key (or query). We already have $\partial M_i / \partial A$: `node_gradients` returned the
gradient with respect to `hook_pattern`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - recompute attention patterns from queries and keys

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `pattern_from_qk`, which takes queries and keys of shape `(batch, seq, n_heads, d_head)` and returns the attention pattern of shape `(batch, n_heads, seq_q, seq_k)`,
exactly as GPT-2 computes it: scale the scores by $1/\sqrt{d_{head}}$, apply the causal mask (a query can't attend to later keys), and softmax over keys. The test compares your
output against the model's own `hook_pattern`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pattern_from_qk(
    q: Float[Tensor, "batch seq n_heads d_head"], k: Float[Tensor, "batch seq n_heads d_head"]
) -> Float[Tensor, "batch n_heads seq_q seq_k"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = t.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(q.shape[-1])
    seq = scores.shape[-1]
    mask = t.triu(t.ones(seq, seq, dtype=t.bool, device=scores.device), diagonal=1)
    return scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pattern_from_qk(pattern_from_qk, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.einsum("bqhd,bkhd->bhqk", q, k)` gives the raw scores. For the mask, `t.triu(t.ones(seq, seq, dtype=t.bool), diagonal=1)` is true exactly where the key position is after the
query position; fill those entries with `-inf` before the softmax.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before implementing the fix, let's look at saturation directly. We'll take head 10.7 (the negative name mover with the largest effect) on one prompt, patch its key vectors, and
compare three things at the final position: the clean attention pattern, the pattern after patching (computed exactly with your function), and the first-order prediction of the new
pattern, $A + J \Delta$, where $J$ is the Jacobian of the softmax at the clean scores.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

layer, head, prompt = 10, 7, 0
q_clean = clean_cache[f"blocks.{layer}.attn.hook_q"][prompt : prompt + 1]
k_clean = clean_cache[f"blocks.{layer}.attn.hook_k"][prompt : prompt + 1]
k_corrupt = corrupt_cache[f"blocks.{layer}.attn.hook_k"][prompt : prompt + 1]

k_patched = k_clean.clone()
k_patched[:, :, head] = k_corrupt[:, :, head]
clean_row = pattern_from_qk(q_clean, k_clean)[0, head, -1]
patched_row = pattern_from_qk(q_clean, k_patched)[0, head, -1]

# First-order prediction: A + J @ (change in scores), with J = diag(A) - A A^T
scale = math.sqrt(model.cfg.d_head)
delta_scores = (q_clean[0, -1, head] @ (k_patched[0, :, head] - k_clean[0, :, head]).T) / scale
jacobian = t.diag(clean_row) - t.outer(clean_row, clean_row)
linear_row = clean_row + jacobian @ delta_scores

tokens = [model.to_string(tok) for tok in ioi.clean_tokens[prompt]]
utils.plot_saturation(clean_row, patched_row, linear_row, tokens, f"Head {layer}.{head}, final position, key patched (prompt {prompt})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/saturation_example.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

On the clean prompt, 10.7 attends from the final position mostly to the indirect object's name. After patching its keys with keys from a prompt containing different names, it no
longer recognises that name, and its attention spreads out (mostly onto the BOS token). The first-order prediction gets the *direction* of the change right but not its size, and it
can even predict negative "probabilities", which the real softmax can never produce. Everything downstream of the pattern then inherits this error.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the QK fix

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `qk_fix_estimates`, which returns QK-fixed estimates for every query node and every key node, with shape `(2, n_layers, n_heads, batch)` (index 0 for queries, 1 for
keys).

For each layer, and for each head:

- **query node**: recompute the pattern using the head's corrupted queries and clean keys;
- **key node**: recompute the pattern using clean queries and the head's corrupted keys;

then take $\sum_{s,t} (A' - A) \odot \partial M / \partial A$ for that head, per prompt. You can avoid a loop over heads for the query and key nodes by noting that recomputing the
pattern with *all* heads' queries patched gives, for each head, exactly the pattern you'd get by patching only that head's query (heads don't interact inside an attention layer).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def qk_fix_estimates(
    clean_cache: dict[str, Tensor], corrupt_cache: dict[str, Tensor], grads: dict[str, Tensor]
) -> Float[Tensor, "2 layer head batch"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_layers = len([name for name in clean_cache if name.endswith("hook_q")])
    out = []
    for which in ["q", "k"]:
        per_layer = []
        for layer in range(n_layers):
            q = clean_cache[f"blocks.{layer}.attn.hook_q"]
            k = clean_cache[f"blocks.{layer}.attn.hook_k"]
            if which == "q":
                q = corrupt_cache[f"blocks.{layer}.attn.hook_q"]
            else:
                k = corrupt_cache[f"blocks.{layer}.attn.hook_k"]
            name = f"blocks.{layer}.attn.hook_pattern"
            delta = pattern_from_qk(q, k) - clean_cache[name]
            # (batch, head, q, k) -> (head, batch)
            per_layer.append((delta * grads[name]).sum((-1, -2)).T)
        out.append(t.stack(per_layer))
    return t.stack(out)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_qk_fix_estimates(qk_fix_estimates, cache_nodes, node_gradients, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For each layer, build the patched queries/keys (all heads patched at once is fine, as explained above), call `pattern_from_qk`, subtract the clean pattern from the cache, multiply
elementwise by `grads[f"blocks.{layer}.attn.hook_pattern"]`, and sum over the last two dimensions. You'll get shape `(batch, n_heads)`; transpose to `(n_heads, batch)`.
</details>

We'll combine this with the ordinary AtP estimates for values and head outputs (where there's no softmax to fix) into a single "AtP + QK fix" estimate:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def atp_qk_fixed(clean_cache: dict[str, Tensor], corrupt_cache: dict[str, Tensor], grads: dict[str, Tensor]) -> Tensor:
    """Per-prompt AtP estimates for all nodes, with queries and keys replaced by their QK-fixed estimates."""
    estimates = atp_estimates(clean_cache, corrupt_cache, grads).clone()
    estimates[:2] = qk_fix_estimates(clean_cache, corrupt_cache, grads)
    return estimates


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

qk_per_prompt = atp_qk_fixed(clean_cache, corrupt_cache, grads)
atp_qk = qk_per_prompt.mean(-1).cpu()

utils.plot_estimate_vs_exact(
    {"AtP": atp, "AtP + QK fix": atp_qk}, exact, "Does the QK fix help?", highlight=["q10.7", "k10.7", "k11.1", "q0.5"]
)
for k, kind in enumerate(KINDS):
    r_atp = t.corrcoef(t.stack([atp[k].flatten(), exact[k].flatten()]))[0, 1]
    r_fix = t.corrcoef(t.stack([atp_qk[k].flatten(), exact[k].flatten()]))[0, 1]
    print(f"{utils.KIND_LABELS[kind]:>12}: Pearson r with exact  AtP {r_atp:.3f}  ->  AtP + QK fix {r_fix:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/qk_fix_scatter.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">       query: Pearson r with exact  AtP 0.878  ->  AtP + QK fix 0.927
         key: Pearson r with exact  AtP 0.842  ->  AtP + QK fix 0.957
       value: Pearson r with exact  AtP 0.971  ->  AtP + QK fix 0.971
 head output: Pearson r with exact  AtP 0.936  ->  AtP + QK fix 0.936</pre>

</details>

The QK fix does what it says. The estimates for queries and keys move much closer to the diagonal: for 10.7's query and key, from about +1.1 to about +1.45 (exact: +1.8). The
correlation for keys goes from 0.84 to 0.96. Values and head outputs are unchanged, as they should be.

But what about recall?

**Make a prediction first:** will the QK fix lower the number of verifications needed to find all 80 important nodes, from AtP's 455?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"Verifications needed to find all {n_important} important nodes:")
print(f"  AtP:          {nodes_for_full_recall(atp, exact, THRESHOLD)}")
print(f"  AtP + QK fix: {nodes_for_full_recall(atp_qk, exact, THRESHOLD)}")
for name in ["k11.1", "q0.5"]:
    i = names.index(name)
    print(f"  {name}: exact {exact.flatten()[i]:+.3f}, AtP {atp.flatten()[i]:+.3f}, AtP + QK fix {atp_qk.flatten()[i]:+.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Verifications needed to find all 80 important nodes:
  AtP:          455
  AtP + QK fix: 491
  k11.1: exact -0.102, AtP -0.003, AtP + QK fix -0.092
  q0.5: exact +0.300, AtP +0.024, AtP + QK fix -0.056</pre>

</details>

<details>
<summary>Help - the QK fix made recall worse?!</summary>

Yes, slightly: the worst-case number of verifications went from 455 to 491. Look at the two query/key false negatives from section 1️⃣:

- **k11.1** is fixed: the QK-fixed estimate (−0.092) is close to the exact effect (−0.102).
- **q0.5** gets *worse*: exact +0.30, AtP +0.024, QK fix −0.056. The QK fix computes the pattern change exactly, but the gradient after the pattern is still a linear approximation, and for a head in layer 0 almost the whole network is "after the pattern".

And the last important node to be found is no longer a query or key at all; it's one of the value/output false negatives, which the QK fix doesn't touch. Fixing the estimates for
the nodes you were already getting roughly right (like 10.7) doesn't help recall, which is limited by the nodes you're getting badly wrong. So the QK fix is a real improvement in
estimate quality, but on its own it doesn't solve the false-negative problem on this task.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- When a patch moves an attention softmax between saturated regions, the gradient can badly misjudge the size of the change.
- Recomputing the attention pattern exactly is cheap, and linearising only after the pattern (the QK fix) substantially improves estimates for queries and keys.
- But better estimates on average aren't the same as fewer false negatives. On IOI, the QK fix doesn't improve worst-case recall, because the remaining false negatives are mostly values and head outputs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Cancellation and GradDrop
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How gradients can cancel

A component's activation reaches the output through many paths: directly through the residual stream, and indirectly through every later attention head and MLP that reads it. The
gradient at the clean input is the *sum* over all these paths. If one path contributes $+1$ and another contributes $-1$, the gradient is zero, and AtP says the component doesn't
matter.

That would be fine if the actual effects also cancelled. But the paths aren't equally linear. Suppose the indirect path goes through a ReLU that's switched on at the clean input,
and the patch switches it off. Then the true effect is the direct path's effect alone, while AtP sees the two paths' clean-input gradients cancel and reports zero.

Kramár et al. call this **cancellation** and propose **GradDrop**. For each layer $\ell$, recompute the gradient with layer $\ell$'s outputs detached from the backward pass (the
forward pass is unchanged, so the Taylor expansion is still taken at the clean input). This removes every path that goes *through* layer $\ell$. Compute the AtP estimate with each
of these modified gradients, take absolute values, and average:

$$
\hat{c}_{\text{GD}}(n) = \mathbb{E}_i\left[\frac{1}{L - 1} \sum_{\ell = 1}^{L} \left|\hat{c}_{\text{AtP}, \ell\text{ dropped}}(n; i)\right|\right]
$$

The idea is that two cancelling paths almost always go through different layers, so dropping one of those layers reveals the other path's contribution. The sum is divided by $L -
1$ because dropping a node's *own* layer always gives zero for that node (all of its effect flows through its own layer's output).

**AtP\*** is the combination of the QK fix and GradDrop.

Note what GradDrop gives up: its scores are absolute values, so they no longer estimate the *signed* effect, and they can overestimate the magnitude. That's the right trade for a
search method, where a false negative is much more costly than a false positive.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A toy model where AtP returns exactly zero

Before running GradDrop on GPT-2, let's build the smallest possible example of cancellation, where we can work everything out by hand. The model has a one-dimensional residual
stream and two layers:

$$
\begin{aligned}
r_0 &= x \\
n &= 2x & \text{(layer 0's output; this is the node we'll patch)} \\
r_1 &= r_0 + n \\
m &= -\text{ReLU}(r_1 - 2) & \text{(layer 1's output)} \\
y &= r_1 + m
\end{aligned}
$$

On the clean input $x = 1$: $n = 2$, $r_1 = 3$, $m = -1$, so $y = 2$. Now patch the node with its value on the corrupted input $x' = 0$, i.e. set $n = 0$ (keeping $r_0 = 1$): then
$r_1 = 1$, the ReLU switches off, $m = 0$, and $y = 1$. The exact effect is $-1$.

What does AtP say? At the clean input, $\partial y / \partial n = 1$ (directly, through $r_1$ into $y$) $- 1$ (through the ReLU, which is on) $= 0$. So AtP's estimate is $\Delta n
\times 0 = 0$.

With GradDrop: dropping layer 1 removes the path through the ReLU, so the gradient becomes $1$ and the estimate is $\Delta n \times 1 = -2$. Dropping layer 0 (the node's own layer)
gives $0$. With $L = 2$ layers, the GradDrop score is $(|-2| + 0) / (2 - 1) = 2$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the toy and its three estimates

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `toy_forward`, which computes $y$ from $x$, optionally replacing the node $n$ with `node_override`, and optionally detaching layer `drop_layer`'s output (0 for $n$, 1 for
$m$) on the backward pass. Then implement `toy_estimates`, which returns a dict with the exact effect, the AtP estimate, and the GradDrop score for patching the node from `x_clean`
to `x_corrupt`. Use autograd for the gradients (don't hard-code them).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def toy_forward(x: Tensor, node_override: Tensor | None = None, drop_layer: int | None = None) -> Tensor:
    """The two-layer cancellation toy. Returns y."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    r0 = x
    n = 2 * x if node_override is None else node_override
    r1 = r0 + (n.detach() if drop_layer == 0 else n)
    m = -t.relu(r1 - 2)
    return r1 + (m.detach() if drop_layer == 1 else m)
    # END SOLUTION


def toy_estimates(x_clean: Tensor, x_corrupt: Tensor) -> dict[str, float]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_clean, n_corrupt = 2 * x_clean, 2 * x_corrupt
    exact = (toy_forward(x_clean, node_override=n_corrupt) - toy_forward(x_clean)).item()

    def atp_with(drop_layer: int | None) -> float:
        n = n_clean.clone().requires_grad_(True)
        y = toy_forward(x_clean, node_override=n, drop_layer=drop_layer)
        if not y.requires_grad:  # dropping the node's own layer cuts every path from n to y
            return 0.0
        (grad,) = t.autograd.grad(y, n)
        return ((n_corrupt - n_clean) * grad).item()

    n_layers = 2
    graddrop = sum(abs(atp_with(layer)) for layer in range(n_layers)) / (n_layers - 1)
    return {"exact": exact, "atp": atp_with(None), "graddrop": graddrop}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_toy(toy_forward, toy_estimates)
    print({key: value + 0.0 for key, value in toy_estimates(t.tensor(1.0), t.tensor(0.0)).items()})  # + 0.0 turns -0.0 into 0.0
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For AtP, make a leaf tensor `n = (2 * x_clean).requires_grad_(True)`, pass it as `node_override`, and get the gradient with `t.autograd.grad(y, n)`. For GradDrop, do the same with
`drop_layer=0` and `drop_layer=1`.

With `drop_layer=0` the node's own output is detached, so `y` doesn't depend on `n` at all and has no `grad_fn`: calling backward on it raises an error. That case is exactly the
"dropping a node's own layer gives zero" case from the formula, so return `0.0` when `y.requires_grad` is `False`.
</details>

<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_toy` passed!
{'exact': -1.0, 'atp': 0.0, 'graddrop': 2.0}</pre>

</details>

AtP misses the node entirely; GradDrop flags it, with a magnitude that's the right order but not the right value (2 instead of 1). For finding important nodes, that's exactly what
we want.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## AtP* on GPT-2

Now let's run the real thing. If you haven't yet implemented the `drop_layer` argument of `node_gradients`, do it now (see the instructions in section 1️⃣), and re-run the test.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tests.test_node_gradients(node_gradients, model, ioi, check_drop=True)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - AtP* scores

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `graddrop_scores`, which returns the AtP* score for every node, with shape `(4, n_layers, n_heads)`. For each layer $\ell$, compute gradients with that layer dropped,
compute the QK-fixed per-prompt estimates (`atp_qk_fixed`), and add their absolute values to a running total. Divide by $L - 1$ and average over prompts.

This needs $L = 12$ backward passes, which is still very cheap compared to 576 forward passes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def graddrop_scores(
    model: TransformerBridge, task: Task, clean_cache: dict[str, Tensor], corrupt_cache: dict[str, Tensor]
) -> Float[Tensor, "kind layer head"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_layers = model.cfg.n_layers
    total = None
    for drop_layer in range(n_layers):
        grads = node_gradients(model, task, drop_layer=drop_layer)
        estimates = atp_qk_fixed(clean_cache, corrupt_cache, grads).abs()
        total = estimates if total is None else total + estimates
    return (total / (n_layers - 1)).mean(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_graddrop_scores(graddrop_scores, cache_nodes, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For each `drop_layer`, call `node_gradients(model, task, drop_layer=drop_layer)`, pass the gradients to `atp_qk_fixed`, and add `.abs()` of the result to a
running total. Take the absolute value **per prompt**, before any averaging. Average over prompts only at the end, after dividing by $L - 1$.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t0 = time.time()
atp_star = graddrop_scores(model, ioi, clean_cache, corrupt_cache).cpu()
print(f"AtP* scores for 576 nodes took {time.time() - t0:.2f}s")

utils.plot_recall_curves(
    {
        "AtP": recall_curve(atp, exact, THRESHOLD),
        "AtP + QK fix": recall_curve(atp_qk, exact, THRESHOLD),
        "AtP* (QK fix + GradDrop)": recall_curve(atp_star, exact, THRESHOLD),
    },
    n_important,
    "Finding the important nodes: does AtP* reduce false negatives?",
    random_band=random_recall_band(exact, THRESHOLD),
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/recall_atp_star.png" width="650">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

AtP* is slightly *worse* than AtP at the very start of the curve (its absolute-value scores promote some nodes whose effects are large on individual prompts but small on average,
so a few unimportant nodes get verified early). But its long tail is much shorter: it finds every important node after verifying about 145 nodes, against 455 for AtP and 491 for
AtP with the QK fix. That's the paper's headline result, reproduced: AtP* trades a little early precision for a large reduction in false negatives.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which ingredient is doing the work?

AtP* combines three changes relative to AtP: the QK fix, gradient dropping, and an aggregation that averages the *absolute value* of per-prompt estimates instead of taking the
absolute value of the average. The paper motivates the second one; the third comes along with it, because GradDrop's scores are defined as sums of absolute values. It's worth
asking which of them is responsible for the improvement, rather than taking the recipe on trust. Let's compare five variants on the number of verifications needed for full recall,
at three importance thresholds.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# GradDrop without the QK fix, for the ablation
total = None
for drop_layer in range(model.cfg.n_layers):
    estimates = atp_estimates(clean_cache, corrupt_cache, node_gradients(model, ioi, drop_layer=drop_layer)).abs()
    total = estimates if total is None else total + estimates
graddrop_no_qk = (total / (model.cfg.n_layers - 1)).mean(-1).cpu()

variants = {
    "AtP": atp.abs(),
    "AtP + QK fix": atp_qk.abs(),
    "AtP + QK fix, mean of |per-prompt|\n(no GradDrop)": qk_per_prompt.abs().mean(-1).cpu(),
    "GradDrop without QK fix": graddrop_no_qk,
    "AtP* (QK fix + GradDrop)": atp_star,
}
thresholds = [0.05, 0.1, 0.2]
table = {name: {th: nodes_for_full_recall(scores, exact, th) for th in thresholds} for name, scores in variants.items()}
display(pd.DataFrame(table).T.rename(columns=lambda th: f"|exact| > {th} ({int((exact.abs() > th).sum())} nodes)"))
utils.plot_ingredients(table, "Verifications needed to find every important node (lower is better)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ingredients.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                                  |exact| > 0.05 (113 nodes)  |exact| > 0.1 (80 nodes)  |exact| > 0.2 (57 nodes)
AtP                                                                      498                       455                       257
AtP + QK fix                                                             491                       491                       279
AtP + QK fix, mean of |per-prompt|\n(no GradDrop)                        228                       148                       108
GradDrop without QK fix                                                  263                       191                       144
AtP* (QK fix + GradDrop)                                                 222                       145                       105</pre>

</details>

<details>
<summary>Help - how should I interpret this table?</summary>

The third row is the surprise. Simply averaging the absolute values of the per-prompt QK-fixed estimates, **without dropping any gradients**, gets almost all of AtP*'s improvement:
148 verifications versus 145 for full AtP* at the 0.1 threshold, and similarly at the other thresholds. GradDrop without the QK fix is worse than both.

So on IOI in GPT-2 Small, gradient dropping itself contributes very little. The ingredient that matters is the change in aggregation, from "absolute value of the average estimate"
to "average of the absolute per-prompt estimates". This doesn't contradict the paper: GradDrop really does fix cancellation, as the toy shows, and Kramár et al. report it helping
on larger models and other tasks. It does show that the false negatives we found in section 1️⃣ are mostly *not* caused by cancellation between paths. The next exercise finds out
what they are caused by.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - look at the false negatives prompt by prompt

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

We have per-prompt exact effects (`exact_per_prompt`, from section 1️⃣) and per-prompt AtP estimates (`atp_per_prompt`). Implement `per_prompt_summary`, which compares
the two for one node. Return a dict with `corr` (Pearson correlation between the two), `frac_negative` (the fraction of prompts where the exact effect is negative),
`mean_exact`, `mean_atp` and `mean_abs_atp` (the mean of the absolute AtP estimates). We then run it on `v4.11`, `z0.10` and `k11.1`.

**Make a prediction first:** AtP says $+0.01$ on average for `v4.11` and exact patching says $-0.30$. Which of these do you expect?

- (a) AtP's per-prompt estimates are noise, uncorrelated with the exact effects.
- (b) AtP's per-prompt estimates track the exact effects, but are shifted by a constant.
- (c) The exact effects have a consistent sign, and AtP gets the sign wrong on every prompt.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def per_prompt_summary(per_exact: Float[Tensor, " batch"], per_atp: Float[Tensor, " batch"]) -> dict[str, float]:
    """How one node's per-prompt AtP estimates compare with its per-prompt exact effects."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    per_exact, per_atp = per_exact.float().cpu(), per_atp.float().cpu()
    return {
        "corr": t.corrcoef(t.stack([per_exact, per_atp]))[0, 1].item(),
        "frac_negative": (per_exact < 0).float().mean().item(),
        "mean_exact": per_exact.mean().item(),
        "mean_atp": per_atp.mean().item(),
        "mean_abs_atp": per_atp.abs().mean().item(),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_per_prompt_summary(per_prompt_summary)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.corrcoef(t.stack([per_exact, per_atp]))[0, 1]` is the Pearson correlation. The difference between `mean_atp` and `mean_abs_atp` is the whole point: take the
absolute value before averaging for the second one.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name in ["v4.11", "z0.10", "k11.1"]:
    k, rest = KINDS.index(name[0]), name[1:]
    layer, head = map(int, rest.split("."))
    summary = per_prompt_summary(exact_per_prompt[k, layer, head], atp_per_prompt[k, layer, head])
    print(
        f"{name}: corr = {summary['corr']:.2f}, exact < 0 on {summary['frac_negative']:.0%} of prompts, "
        f"mean exact = {summary['mean_exact']:+.3f}, mean AtP = {summary['mean_atp']:+.3f}, "
        f"mean |AtP| = {summary['mean_abs_atp']:.3f}"
    )
    if name == "v4.11":
        utils.plot_per_prompt(exact_per_prompt[k, layer, head], atp_per_prompt[k, layer, head], name)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/per_prompt_v4_11.png" width="450">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">v4.11: corr = 0.82, exact < 0 on 86% of prompts, mean exact = -0.303, mean AtP = +0.012, mean |AtP| = 0.192
z0.10: corr = 0.86, exact < 0 on 72% of prompts, mean exact = -0.146, mean AtP = +0.005, mean |AtP| = 0.229
k11.1: corr = 0.92, exact < 0 on 62% of prompts, mean exact = -0.102, mean AtP = -0.003, mean |AtP| = 0.323</pre>

</details>

<details>
<summary>Answer and discussion</summary>

The answer is **(b)**. Per prompt, AtP is a good estimate of *how much this prompt differs from the others*: the correlations are 0.82 to 0.92. But its estimates are shifted
relative to the truth by a roughly constant offset (for v4.11, about +0.3), so they're centred on zero while the exact effects are centred on −0.3. The effect of 4.11 has a part
that varies from prompt to prompt (which AtP captures) and a consistent part (which AtP misses, presumably because of a nonlinearity somewhere downstream that the first-order
approximation can't see).

This explains the ablation. Taking the absolute value *before* averaging means a node whose per-prompt estimates swing between, say, −0.3 and +0.3 gets a score of about 0.2 rather
than 0. It's a cheap way to say "this node matters on individual prompts, even if I can't estimate its average effect", which is exactly the right instinct for a search method.
GradDrop's definition happens to include it.

The general lesson: when you use a recipe from a paper, ablate it on your own task. The mechanism that helps may not be the one you were told about.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - change the corruption

All our conclusions so far are for one corruption. [8.2] showed that the gentler `"s2"` corruption (replace only the second occurrence of the subject's name) changes which circuit
edges look important. Below, we rebuild everything for the `"s2"` corruption and rerun the comparison.

**Make a prediction first:** will the per-prompt absolute-value aggregation still be doing most of the work?

You can also try changing `THRESHOLD`, or the number of prompts (with fewer prompts, per-prompt effects matter more).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CORRUPTION = "s2"

play = make_ioi_task(model, 64, seed=0, corruption=CORRUPTION)
play = Task(play.clean_tokens.to(device), play.corrupt_tokens.to(device), play.answers.to(device), play.metric)
play_clean, play_corrupt = cache_nodes(model, play.clean_tokens), cache_nodes(model, play.corrupt_tokens)
play_exact = exact_node_effects(model, play, play_clean, play_corrupt).cpu()
play_grads = node_gradients(model, play)
play_atp = atp_estimates(play_clean, play_corrupt, play_grads).mean(-1).cpu()
play_qk_pp = atp_qk_fixed(play_clean, play_corrupt, play_grads)
play_star = graddrop_scores(model, play, play_clean, play_corrupt).cpu()

print(f"Corruption '{CORRUPTION}': {int((play_exact.abs() > THRESHOLD).sum())} important nodes")
for name, scores in {
    "AtP": play_atp,
    "AtP + QK fix": play_qk_pp.mean(-1).cpu(),
    "mean |per-prompt| (no GradDrop)": play_qk_pp.abs().mean(-1).cpu(),
    "AtP*": play_star,
}.items():
    print(f"  {name:<32} verifications for full recall: {nodes_for_full_recall(scores, play_exact, THRESHOLD)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Corruption 's2': 66 important nodes
  AtP                              verifications for full recall: 333
  AtP + QK fix                     verifications for full recall: 351
  mean |per-prompt| (no GradDrop)  verifications for full recall: 88
  AtP*                             verifications for full recall: 87</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The same pattern as with the ABC corruption. The QK fix on its own doesn't shorten the tail (351 versus 333 verifications), AtP* shortens it a lot (87), and averaging the absolute
per-prompt estimates without any gradient dropping gets essentially all of that gain (88). So the ablation result isn't specific to one corruption of IOI.

It is still specific to IOI in GPT-2 Small, though. If you want to find a setting where GradDrop earns its keep, see the bonus section.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The whole picture

Here are all five variants as recall curves, for both corruptions, with the 200-random-orderings band on the same axes. A curve that reaches the top early is a method that
finds every important node with few exact patches.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

total = None
for drop_layer in range(model.cfg.n_layers):
    estimates = atp_estimates(play_clean, play_corrupt, node_gradients(model, play, drop_layer=drop_layer)).abs()
    total = estimates if total is None else total + estimates
play_graddrop_no_qk = (total / (model.cfg.n_layers - 1)).mean(-1).cpu()

signature = {
    "ABC corruption": (exact, {
        "AtP": atp, "AtP + QK fix": atp_qk, "QK fix + mean |per-prompt|": qk_per_prompt.abs().mean(-1).cpu(),
        "GradDrop without QK fix": graddrop_no_qk, "AtP*": atp_star,
    }),
    "s2 corruption": (play_exact, {
        "AtP": play_atp, "AtP + QK fix": play_qk_pp.mean(-1).cpu(), "QK fix + mean |per-prompt|": play_qk_pp.abs().mean(-1).cpu(),
        "GradDrop without QK fix": play_graddrop_no_qk, "AtP*": play_star,
    }),
}
colours = {"AtP": "#9aa5b1", "AtP + QK fix": "#5c6b7a", "QK fix + mean |per-prompt|": "#d18f00",
           "GradDrop without QK fix": "#7fb3d5", "AtP*": "#2a6f97"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, constrained_layout=True)
for ax, (title, (truth, variants_here)) in zip(axes, signature.items()):
    n_imp = int((truth.abs() > THRESHOLD).sum())
    mean, low, high = (c.numpy() for c in random_recall_band(truth, THRESHOLD))
    x = range(1, len(mean) + 1)
    ax.fill_between(x, low, high, color="gray", alpha=0.2, label="random order (5-95%)")
    for name, scores in variants_here.items():
        curve = recall_curve(scores, truth, THRESHOLD).numpy()
        ax.plot(x, curve, color=colours[name], lw=2.2 if name == "AtP*" else 1.6,
                label=f"{name} ({nodes_for_full_recall(scores, truth, THRESHOLD)})")
    ax.axvline(n_imp, color="k", lw=0.8, ls=":")
    ax.set(xscale="log", xlabel="nodes verified with exact patching (log scale)", ylim=(0, 1.03),
           title=f"{title}: {n_imp} important nodes")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right", title="variant (verifications for full recall)", title_fontsize=8)
axes[0].set_ylabel("fraction of important nodes found")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/recall_signature.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Every method starts the same way: its first 20 or so picks are all important nodes, so the curves rise together (on a log axis, $k/80$ is a
smooth curve). They separate on the long tail. With the ABC corruption, AtP and AtP + QK fix reach full recall at 455 and 491; every variant that averages absolute per-prompt
estimates gets there by about 150 (QK fix + mean |per-prompt| 148, AtP\* 145; the orange curve is hidden under AtP\*'s). GradDrop without the QK fix lands in between at 191. The
`s2` corruption tells the same story at a smaller scale: 333 and 351 against 88 and 87, with GradDrop without the QK fix at 132.

The grey band is 200 random orderings. It needs almost all 576 verifications for full recall, so every method is far better than chance; the question was only ever about the
tail.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Gradients through different paths can cancel even when the paths' actual effects don't, making AtP return exactly zero for a component that matters. GradDrop fixes this by removing one layer's paths at a time.
- AtP* (QK fix + GradDrop) dramatically shortens the long tail on IOI: every important node is found after about 145 verifications instead of 455.
- But an ablation shows that on this task, almost all of the improvement comes from averaging absolute per-prompt estimates, not from gradient dropping. AtP's false negatives here are nodes whose per-prompt estimates track the true variation but miss a consistent offset.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ AtP at Scale: Neurons and Verification
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why AtP exists

On 576 attention nodes, exact patching takes ten seconds, so there's little reason to approximate. The point of attribution patching is scale. GPT-2 Small has 12 × 3072 = 36,864
MLP neurons; patching each one exactly is 36,864 forward passes (about ten minutes here, and hours or days for a model a hundred times larger). AtP scores all of them with two
forward passes and one backward pass.

So for neurons, the realistic workflow is: score everything with AtP (or AtP*), verify a **budget** of the top-ranked neurons with exact patching, and then ask how confident you
can be that nothing important is hiding in the unverified remainder.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - AtP for every MLP neuron

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `neuron_atp`, which returns the AtP estimate (averaged over prompts) for every neuron in every MLP layer, with shape `(n_layers, d_mlp)`. A neuron's activation is its
value at `blocks.{layer}.mlp.hook_post` (after the nonlinearity), at all positions. You'll need the corrupted activations (one forward pass on the corrupted prompts) and the
gradient of the summed metric with respect to the clean activations (one forward and backward pass on the clean prompts). For each neuron, sum (corrupt − clean) × gradient over
positions, then average over prompts.

As with the attention nodes, we'll also want the per-prompt estimates later: if `per_prompt` is true, skip the average and return shape `(n_layers, d_mlp, batch)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def neuron_atp(model: TransformerBridge, task: Task, per_prompt: bool = False) -> Tensor:
    """
    AtP estimate for every MLP neuron: shape (n_layers, d_mlp) averaged over prompts, or (n_layers, d_mlp, batch)
    if per_prompt is True.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    names = [f"blocks.{layer}.mlp.hook_post" for layer in range(model.cfg.n_layers)]
    with t.no_grad():
        _, corrupt = model.run_with_cache(task.corrupt_tokens, names_filter=lambda name: name in names)
    store = {}

    def keep(act: Tensor, hook, name: str) -> Tensor:
        act.requires_grad_(True)
        act.retain_grad()
        store[name] = act
        return act

    with t.enable_grad():
        hooks = [(name, partial(keep, name=name)) for name in names]
        metric = task.metric(model.run_with_hooks(task.clean_tokens, fwd_hooks=hooks), task.answers)
        metric.sum().backward()
    estimates = t.stack([((corrupt[name] - store[name].detach()) * store[name].grad).sum(1).T for name in names])
    return estimates if per_prompt else estimates.mean(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_neuron_atp(neuron_atp, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

This is `node_gradients` and `atp_estimates` again, with one hook per layer at `blocks.{layer}.mlp.hook_post`. `hook_post` has shape `(batch, seq, d_mlp)`. Sum
`(corrupt - clean) * grad` over positions (dimension 1) and transpose to `(d_mlp, batch)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - exact patching for selected neurons, and for groups of neurons

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `group_effects`, which takes a list of groups (each group a list of `(layer, neuron)` pairs), patches *all* neurons in a group at once with their corrupted values, and
returns the average change in metric for each group. Then implement `exact_neuron_effects` in terms of it (each neuron is a group of one).

Cache the corrupted `hook_post` activations once at the start, rather than recomputing them for every group.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def group_effects(model: TransformerBridge, task: Task, groups: list[list[tuple[int, int]]]) -> Float[Tensor, " n_groups"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    names = [f"blocks.{layer}.mlp.hook_post" for layer in range(model.cfg.n_layers)]
    _, corrupt = model.run_with_cache(task.corrupt_tokens, names_filter=lambda name: name in names)
    clean = task.metric(model(task.clean_tokens), task.answers)
    effects = []
    for group in groups:
        by_layer: dict[int, list[int]] = {}
        for layer, idx in group:
            by_layer.setdefault(layer, []).append(idx)
        hooks = []
        for layer, idxs in by_layer.items():
            name = f"blocks.{layer}.mlp.hook_post"

            def patch(act: Tensor, hook, idxs=idxs, name=name) -> Tensor:
                act[:, :, idxs] = corrupt[name][:, :, idxs]
                return act

            hooks.append((name, patch))
        patched = task.metric(model.run_with_hooks(task.clean_tokens, fwd_hooks=hooks), task.answers)
        effects.append((patched - clean).mean())
    return t.stack(effects)
    # END SOLUTION


def exact_neuron_effects(model: TransformerBridge, task: Task, neurons: list[tuple[int, int]]) -> Float[Tensor, " n_neurons"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return group_effects(model, task, [[neuron] for neuron in neurons])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_group_effects(group_effects, exact_neuron_effects, model, ioi)
    tests.test_exact_neuron_effects(exact_neuron_effects, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Group the neurons of one group by layer, so that each layer gets a single hook that sets `act[:, :, idxs] = corrupt[name][:, :, idxs]`. Bind `idxs` and `name` as
default arguments of the hook. One `run_with_hooks` call per group, with all of that group's hooks.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the experiment. We score all neurons with AtP, verify the top 100 with exact patching, and, as a control, also patch 300 neurons chosen uniformly at random. If AtP's ranking is
useful, the top 100 should contain neurons with much larger effects than the random sample, and AtP's estimates should agree with the exact effects on both groups.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t0 = time.time()
n_atp = neuron_atp(model, ioi).cpu()
print(f"AtP for all {n_atp.numel():,} neurons took {time.time() - t0:.2f}s")

d_mlp = model.cfg.d_mlp
BUDGET = 100
top_flat = n_atp.flatten().abs().argsort(descending=True)[:BUDGET]
generator = t.Generator().manual_seed(0)
random_flat = t.randperm(n_atp.numel(), generator=generator)[:300]
selected = [(i // d_mlp, i % d_mlp) for i in t.cat([top_flat, random_flat]).tolist()]

t0 = time.time()
neuron_exact = exact_neuron_effects(model, ioi, selected).cpu()
print(f"Exact patching of {len(selected)} neurons took {time.time() - t0:.1f}s")

is_top = t.zeros(len(selected), dtype=t.bool)
is_top[:BUDGET] = True
sel_atp = n_atp.flatten()[t.cat([top_flat, random_flat])]
utils.plot_neurons(sel_atp, neuron_exact, is_top, "MLP neurons: AtP vs exact patching")
print(f"Mean |exact effect|: AtP's top {BUDGET}: {neuron_exact[is_top].abs().mean():.4f}, random: {neuron_exact[~is_top].abs().mean():.4f}")
print(f"Pearson r (AtP vs exact): top {BUDGET}: {t.corrcoef(t.stack([sel_atp[is_top], neuron_exact[is_top]]))[0, 1]:.3f}, random: {t.corrcoef(t.stack([sel_atp[~is_top], neuron_exact[~is_top]]))[0, 1]:.3f}")
print(f"Largest |exact effect| among the random neurons: {neuron_exact[~is_top].abs().max():.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/neurons.png" width="550">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">AtP for all 36,864 neurons took 0.05s
Exact patching of 400 neurons took 6.9s
Mean |exact effect|: AtP's top 100: 0.0574, random: 0.0013
Pearson r (AtP vs exact): top 100: 0.924, random: 0.960
Largest |exact effect| among the random neurons: 0.0613</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The ranking is useful. AtP's top 100 neurons have a mean absolute effect of 0.057, about 44 times that of the random neurons (0.0013). The random neurons all sit in a tight cluster
at the origin: most neurons do almost nothing on this task, which is what you'd expect when 36,864 neurons share an effect of a few logits.

On its top 100, AtP is also a decent estimator (r = 0.92), with a few visible misses. The neuron at the far left has an exact effect of about −0.38 but an estimate of about −0.15;
one neuron with an exact effect near −0.09 gets a *positive* estimate; another with almost no effect is estimated at +0.12.

The plot can't show us the neurons that matter most for recall: important neurons that AtP ranked *low*. The random sample is our only window onto those, and 300 neurons out of
36,764 is a small window (the largest random effect is 0.06). That's what the next subsection is for.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Checking the remainder with group tests

We've verified 100 of 36,864 neurons. Could an important neuron be hiding among the other 36,764? We can't patch them all individually (that's the whole problem), but we can patch
them in **groups**. If we patch a random group of 1,000 unverified neurons together and the metric barely moves, then (if effects add up, at least approximately) no single neuron
in that group can have had a large effect, unless its effect was cancelled by others in the same group.

That caveat is important: group tests can be fooled by cancellation between neurons in the same group, and by non-additive effects (remember how non-additive edge effects were in
[8.2]). Kramár et al. develop a more careful version of this idea, with random subsets and a statistical bound; here we'll do the simple version and look at what it tells us.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

verified = set(top_flat.tolist())
remainder = t.tensor([i for i in range(n_atp.numel()) if i not in verified])
GROUP_SIZE, N_GROUPS = 1000, 30
generator = t.Generator().manual_seed(1)
groups = []
for _ in range(N_GROUPS):
    members = remainder[t.randperm(len(remainder), generator=generator)[:GROUP_SIZE]]
    groups.append([(i // d_mlp, i % d_mlp) for i in members.tolist()])
remainder_effects = group_effects(model, ioi, groups).cpu()

# For comparison: groups of the same size drawn from all neurons, including the verified top 100
all_groups = []
for _ in range(N_GROUPS):
    members = t.randperm(n_atp.numel(), generator=generator)[:GROUP_SIZE]
    all_groups.append([(i // d_mlp, i % d_mlp) for i in members.tolist()])
all_effects = group_effects(model, ioi, all_groups).cpu()

top_group = group_effects(model, ioi, [[(i // d_mlp, i % d_mlp) for i in top_flat.tolist()]]).cpu()
print(f"Patching all {BUDGET} verified top neurons together: {top_group.item():+.3f}")
print(f"Groups of {GROUP_SIZE} unverified neurons: mean {remainder_effects.mean():+.3f}, most extreme {remainder_effects[remainder_effects.abs().argmax()]:+.3f}")
print(f"Groups of {GROUP_SIZE} neurons from all neurons: mean {all_effects.mean():+.3f}, most extreme {all_effects[all_effects.abs().argmax()]:+.3f}")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(remainder_effects.numpy(), bins=15, alpha=0.7, label=f"groups of {GROUP_SIZE} unverified neurons")
ax.hist(all_effects.numpy(), bins=15, alpha=0.7, label=f"groups of {GROUP_SIZE} neurons from all neurons")
ax.axvline(top_group.item(), color="tab:red", lw=2, label=f"the {BUDGET} verified top neurons, together")
ax.set_xlabel("change in logit diff when the whole group is patched")
ax.set_ylabel("number of groups")
ax.set_title("Group tests: is anything important left unverified?")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/group_tests.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Patching all 100 verified top neurons together: -1.031
Groups of 1000 unverified neurons: mean -0.040, most extreme -0.426
Groups of 1000 neurons from all neurons: mean -0.043, most extreme -0.526</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Patching the 100 verified neurons together takes about a third off the clean logit difference of 2.93, so they matter, but MLP neurons are far from the whole story on IOI (the
attention heads do most of the work).

Most groups of 1,000 unverified neurons have small effects, within about ±0.2, and their mean is slightly negative (−0.04). That's what lots of tiny effects adding up looks like.
But **one group stands out at −0.43**, larger than every single verified neuron except one. Either many small effects happen to add up in that group, or there's an important neuron
in it that AtP ranked outside its top 100. The group test can't tell these apart; it only tells you where to look.

Also notice that the groups drawn from *all* neurons (which contain about 2.7 verified neurons each, on average) don't look clearly different from the groups of unverified neurons.
At this group size, the diffuse small effects make the spread of group effects wide, so the test is not very sensitive. That's a real limitation of naive group testing, and it's
one reason the paper's version is more careful.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Looking inside the outlier: adaptive group testing

One group of 1,000 neurons has an effect of −0.43. If a single neuron is responsible, we can find it without patching all 1,000 individually: split the group in half, patch each
half, and recurse into any half whose effect is still large. If one neuron is responsible, this takes about $2 \log_2 1000 \approx 20$ group patches instead of 1,000. This is
**adaptive group testing**, the same idea that's used to find a few defective items among many with few tests (pooled testing for infections is the best-known example).

It relies on the same assumption as the group test itself: that effects roughly add up. If a group contains one neuron with effect $+0.3$ and another with $-0.3$, the group looks
harmless and bisection never looks inside it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `bisect_group`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `bisect_group`. It takes a group of neurons, a function `effect_fn` that returns the (scalar) effect of patching a group, and a threshold. Measure the group's effect; if
its absolute value is below the threshold, stop. Otherwise, if the group is a single neuron, report it, and if not, split it into two halves and recurse into both. Return the list
of `(neuron, effect)` pairs found, and the total number of times `effect_fn` was called.

Taking `effect_fn` as an argument (rather than calling `group_effects` directly) keeps the search logic separate from the model, which is what lets the test check it on a synthetic
problem with known answers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def bisect_group(
    group: list[tuple[int, int]], effect_fn: Callable[[list[tuple[int, int]]], float], threshold: float
) -> tuple[list[tuple[tuple[int, int], float]], int]:
    """
    Recursively halves `group`, descending only into halves with |effect| >= threshold, down to single neurons.
    Returns (found, n_calls): the single neurons with |effect| >= threshold together with their effects, and the
    number of calls made to effect_fn.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_calls = 0

    def recurse(subgroup: list[tuple[int, int]]) -> list[tuple[tuple[int, int], float]]:
        nonlocal n_calls
        n_calls += 1
        effect = effect_fn(subgroup)
        if abs(effect) < threshold:
            return []
        if len(subgroup) == 1:
            return [(subgroup[0], effect)]
        mid = len(subgroup) // 2
        return recurse(subgroup[:mid]) + recurse(subgroup[mid:])

    found = recurse(group)
    return found, n_calls
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_bisect_group(bisect_group)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A recursive inner function is the simplest way to write this. Use a `nonlocal` counter (or a one-element list) to count the calls to `effect_fn`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now let's bisect the outlier group. Each call to `effect_fn` is one `group_effects` call, which costs a few forward passes.

**Make a prediction first:** if one neuron in the group of 1,000 is responsible, how many group patches will bisection need to find it? And how many if two are?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

worst = int(remainder_effects.abs().argmax())
found, n_calls = bisect_group(groups[worst], lambda group: group_effects(model, ioi, [group]).item(), threshold=0.1)

print(f"Group {worst} (effect {remainder_effects[worst]:+.3f}): bisection used {n_calls} group patches")
abs_atp = n_atp.abs()
for (layer, idx), effect in found:
    rank = int((abs_atp > abs_atp[layer, idx]).sum()) + 1
    print(f"  L{layer}N{idx}: exact effect {effect:+.3f}, AtP estimate {n_atp[layer, idx]:+.4f} (AtP rank {rank:,} of {n_atp.numel():,})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Group 5 (effect -0.426): bisection used 21 group patches
  L1N79: exact effect -0.322, AtP estimate -0.0056 (AtP rank 1,222 of 36,864)</pre>

</details>

There it is: a single neuron in layer 1 with an exact effect of −0.32, almost as large as the largest neuron effect we verified, which AtP estimated at −0.006 and ranked 1,222nd.
That's a false negative by a factor of about 57, and with a budget of 100 verifications we'd never have looked at it. Bisection found it with 21 group patches.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - why did AtP miss this neuron?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Let's diagnose this false negative the same way we diagnosed `v4.11` in section 3️⃣. First implement `per_prompt_neuron_effects`: the exact effect of patching one neuron (at
every position) with its corrupted activation, **per prompt**, with shape `(batch,)`. Then, for the neuron found above, the cell below:

1. computes its activation (`hook_post`) on the clean and corrupted prompts, and the mean absolute change at each position (which position does the patch actually change, and which
   token is there?);
2. compares its per-prompt exact effects with its per-prompt AtP estimates using your `per_prompt_summary`;
3. ranks it among all 36,864 neurons by the *mean of the absolute per-prompt estimates*, the aggregation that did most of AtP\*'s work on attention nodes.

**Make a prediction first:** which of the explanations from section 3️⃣ do you expect: (a) noise, (b) tracking with an offset, or (c) a consistent sign error?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def per_prompt_neuron_effects(model: TransformerBridge, task: Task, layer: int, idx: int) -> Float[Tensor, " batch"]:
    """Exact per-prompt effect of patching neuron `idx` of MLP layer `layer` with its corrupted activation."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    name = f"blocks.{layer}.mlp.hook_post"
    corrupt_act = model.run_with_cache(task.corrupt_tokens, names_filter=name)[1][name][:, :, idx]

    def patch_neuron(act: Tensor, hook) -> Tensor:
        act[:, :, idx] = corrupt_act
        return act

    clean = task.metric(model(task.clean_tokens), task.answers)
    patched = task.metric(model.run_with_hooks(task.clean_tokens, fwd_hooks=[(name, patch_neuron)]), task.answers)
    return patched - clean
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_per_prompt_neuron_effects(per_prompt_neuron_effects, model, ioi)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

It's `group_effects` for a group of one, without the final `.mean()`. Cache the corrupted `hook_post` of that layer, patch `act[:, :, idx]` with it, and subtract the
clean per-prompt metric from the patched one.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

(layer, idx), _ = found[0]
name = f"blocks.{layer}.mlp.hook_post"
with t.no_grad():
    clean_act = model.run_with_cache(ioi.clean_tokens, names_filter=name)[1][name][:, :, idx]
    corrupt_act = model.run_with_cache(ioi.corrupt_tokens, names_filter=name)[1][name][:, :, idx]

change = (corrupt_act - clean_act).abs().mean(0)
str_tokens = [model.to_string(tok) for tok in ioi.clean_tokens[0]]
print("Largest mean |activation change| by position (tokens shown for prompt 0):")
for pos in change.argsort(descending=True)[:3].tolist():
    print(
        f"  position {pos:>2} {str_tokens[pos]!r:<9} change {change[pos]:.3f}  "
        f"(clean mean {clean_act[:, pos].mean():+.3f}, corrupt mean {corrupt_act[:, pos].mean():+.3f})"
    )

per_exact = per_prompt_neuron_effects(model, ioi, layer, idx).cpu()
neuron_pp = neuron_atp(model, ioi, per_prompt=True).cpu()
per_atp = neuron_pp[layer, idx]
utils.plot_per_prompt(per_exact, per_atp, f"L{layer}N{idx}")

summary = per_prompt_summary(per_exact, per_atp)
abs_scores = neuron_pp.abs().mean(-1)
rank_abs = int((abs_scores > abs_scores[layer, idx]).sum()) + 1
print(
    f"corr = {summary['corr']:.2f}, exact < 0 on {summary['frac_negative']:.0%} of prompts, "
    f"mean exact = {summary['mean_exact']:+.3f}, mean AtP = {summary['mean_atp']:+.3f}, mean |AtP| = {summary['mean_abs_atp']:.3f}"
)
print(f"Rank by |mean AtP|: {int((abs_atp > abs_atp[layer, idx]).sum()) + 1:,}   rank by mean |per-prompt AtP|: {rank_abs:,}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/per_prompt_neuron.png" width="450">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Largest mean |activation change| by position (tokens shown for prompt 0):
  position 10 ' Mark'   change 2.551  (clean mean +2.390, corrupt mean -0.161)
  position 14 ' to'     change 0.044  (clean mean +0.159, corrupt mean +0.142)
  position  4 ' Mark'   change 0.023  (clean mean -0.134, corrupt mean -0.127)
corr = 0.77, exact < 0 on 94% of prompts, mean exact = -0.322, mean AtP = -0.006, mean |AtP| = 0.136
Rank by |mean AtP|: 1,222   rank by mean |per-prompt AtP|: 12</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

**What the neuron does.** Almost all of the change happens at position 10, the second mention of the subject (S2, `' Mark'` in prompt 0). On clean prompts the neuron fires strongly
there (mean activation +2.39); on the ABC-corrupted prompts, where the name at that position is *not* a repeat, it's essentially off (−0.16). At the first mention of the same name
(position 4) it does nothing. So, on this data, it behaves like a duplicate-name detector in layer 1, which fits what we know about IOI: the circuit needs to know that S2 is a
repeated name, and the early "duplicate token" signal is where that starts.

**Why AtP misses it.** The answer is (b), the same as for `v4.11`. The per-prompt estimates track the exact effects (r = 0.77), but they sit about 0.3 above the diagonal, so they
straddle zero and average to −0.006, while the exact effect is negative on 94% of prompts and averages −0.32. Switching a neuron from +2.4 to −0.16 is a large, discrete change, and
a first-order Taylor expansion around the clean activation underestimates it by a roughly constant amount.

**What would have caught it.** Scoring by the mean of the *absolute* per-prompt estimates ranks this neuron 12th out of 36,864, well inside a budget of 100 verifications. So the
neuron-level false negative has the same cause, and the same cure, as the attention-node false negatives in section 3️⃣: AtP's per-prompt estimates carry the signal, and averaging
them signed throws it away.

The group test plus bisection found the neuron with no knowledge of any of this, which is the point of having a check on the unverified remainder: it catches failure modes you
didn't anticipate.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- For MLP neurons, exact patching is expensive and AtP is nearly free: one backward pass scores all 36,864 neurons.
- A budgeted workflow (rank cheaply, verify the top of the ranking exactly) finds neurons with much larger effects than random sampling.
- Group tests give a cheap check on the unverified remainder, as long as you remember that cancellation within a group and non-additive effects can fool them.
- When a group test flags something, adaptive group testing (bisection) can find the responsible neuron in
  about $2\log_2(\text{group size})$ patches. Here it found a layer-1 neuron with an exact effect of −0.32
  that AtP had ranked 1,222nd, and the diagnosis was the same as for the attention nodes: per-prompt estimates
  that track the truth with an offset, which the mean-of-absolute-values aggregation catches.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Five questions about runs you haven't seen. For each one, the cell after it shows the change in code; don't run it until you've answered.

1. Answer every question in `my_answers` below, with one sentence of reasoning in `my_reasons`.
2. Run the cell to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers and what a good mental model would have said.

Interval questions give full points for the right interval and nothing for any other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy, one word): the toy at x = 2

**From the lesson.** At $x = 1$ the cancellation toy gave exact $-1$, AtP $0$ and GradDrop $2$: AtP missed a real effect and GradDrop caught it.

**This question changes.** You start from the clean input $x = 2$ instead, and still patch the node to its value at $x' = 0$.

```diff
- toy_estimates(t.tensor(1.0), t.tensor(0.0))
+ toy_estimates(t.tensor(2.0), t.tensor(0.0))
```

**Question.** Which estimate gets the exact effect right? Answer `atp`, `graddrop`, `both` or `neither`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q2 (Medium, five intervals): a higher bar for "important"

**From the lesson.** At threshold 0.1, AtP\* needed 145 verifications to find all 80 important nodes, and 105 at threshold 0.2.

**This question changes.** You count a node as important only if its exact effect is above 0.3.

```diff
- nodes_for_full_recall(atp_star, exact, 0.1)
+ nodes_for_full_recall(atp_star, exact, 0.3)
```

**Question.** How many verifications does AtP\* need to find every important node?

| a | b | c | d | e |
|---|---|---|---|---|
| fewer than 80 | 80 to 130 | 130 to 200 | 200 to 400 | 400 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium, five intervals): twice the prompts

**From the lesson.** On 64 prompts, AtP's estimates for the 144 query nodes had Pearson r = 0.878 with exact patching.

**This question changes.** You use 128 prompts (the first 64 are the same ones).

```diff
- ioi = make_ioi_task(model, 64, seed=0)
+ ioi = make_ioi_task(model, 128, seed=0)
```

**Question.** What is the Pearson correlation between AtP and exact patching on the query nodes?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.7 | 0.7 to 0.8 | 0.8 to 0.9 | 0.9 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Medium, five intervals): fewer prompts and the QK fix

**From the lesson.** On 64 prompts, the QK fix made full recall *more* expensive: 491 verifications against AtP's 455.

**This question changes.** You use only 16 prompts.

```diff
- ioi = make_ioi_task(model, 64, seed=0)
+ ioi = make_ioi_task(model, 16, seed=0)
```

**Question.** How many verifications does the QK fix save at full recall on 16 prompts? Subtract the cost with the QK fix from the cost of plain AtP. A negative answer means the fix costs extra.

| a | b | c | d | e |
|---|---|---|---|---|
| below -100 | -100 to -25 | -25 to 25 | 25 to 100 | 100 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard, five intervals): smaller groups

**From the lesson.** Groups of 1,000 unverified neurons flagged one group at −0.43, and bisecting it took 21 group patches and found L1N79.

**This question changes.** You draw 60 groups of 500 instead of 30 groups of 1,000, and bisect the most extreme one.

```diff
- GROUP_SIZE, N_GROUPS = 1000, 30
+ GROUP_SIZE, N_GROUPS = 500, 60
```

**Question.** How many group patches does the bisection use?

| a | b | c | d | e |
|---|---|---|---|---|
| fewer than 8 | 8 to 14 | 14 to 24 | 24 to 40 | 40 or more |

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {  # Q1: "atp", "graddrop", "both" or "neither"; Q2 to Q5: "a" to "e"
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Word

quiz = Quiz(
    {
        "Q1": Word("atp", points=1, choices=("atp", "graddrop", "both", "neither")),
        "Q2": Interval("b", points=2),
        "Q3": Interval("d", points=2),
        "Q4": Interval("e", points=2),
        "Q5": Interval("c", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Reveal Q1</summary>

**atp** (1 point). At $x = 2$ the exact effect is $0$, AtP says $0$ and GradDrop says $4$.

From $x = 2$, $r_1 = 6$, and patching $n$ from 4 to 0 gives $r_1 = 2$: the ReLU input $r_1 - 2$ goes from 4 to 0, so the ReLU stays on (at its edge) the whole way, and the
two paths really do cancel. AtP is right. GradDrop drops layer 1, sees only the direct path, and reports $|{-4}| = 4$: a false positive. That's the trade GradDrop makes on
purpose. It turns possible cancellation into a large score, so it can't tell real cancellation from the kind that hides an effect.
</details>

<details>
<summary>Reveal Q2</summary>

**b, 80 to 130** (2 points). AtP\* needs **105** verifications for the 42 nodes above 0.3, the same as at threshold 0.2.

Raising the bar removes the small important nodes, but the last important node AtP\* finds is the same one at 0.2 and 0.3: a large node it ranks around 105th. Full recall
is set by the single worst-ranked important node, not by how many there are. If you predicted something well below 105, you were thinking of recall as an average.
</details>

<details>
<summary>Reveal Q3</summary>

**d, 0.8 to 0.9** (2 points). The query nodes' Pearson r is **0.871** on 128 prompts, against 0.878 on 64.

More prompts make both the exact effects and the AtP estimates less noisy, but AtP's error on queries is systematic (attention saturation, section 2️⃣), not noise. So the
correlation barely moves. More data doesn't fix a biased estimator.
</details>

<details>
<summary>Reveal Q4</summary>

**e, 100 or more** (2 points). On 16 prompts the QK fix saves **539 − 343 = 196** verifications at full recall (88 important nodes).

The finding that the QK fix doesn't help was specific to 64 prompts with the ABC corruption. With 16 prompts the averages are noisier and a different set of nodes crosses the 0.1
threshold (88 instead of 80). If you chose b, you may have carried over the saving of 455 − 491 = −36 from 64 prompts. Full recall depends on which important node AtP ranks last, and that depends on the data. This is the lesson's ablation point again: test a recipe on your own setting.
</details>

<details>
<summary>Reveal Q5</summary>

**c, 14 to 24** (3 points). The most extreme group of 500 has an effect of −0.390, and bisection uses **19** group patches to find L1N79 again.

Each halving costs two patches. A group of 500 needs about $\log_2 500 \approx 9$ halvings, so about $2 \times 9 + 1 = 19$ calls when one neuron is responsible, against 21 for a
group of 1,000. Halving the group size saves only one level. If you predicted about half of 21, you were thinking linearly about a logarithmic search.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The cell below runs every quiz question and checks the written key against the runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

EDGES_Q2 = [80, 130, 200, 400]
EDGES_Q3 = [0.5, 0.7, 0.8, 0.9]
EDGES_Q4 = [-100, -25, 25, 100]
EDGES_Q5 = [8, 14, 24, 40]


def letter(value: float, edges: list[float]) -> str:
    """The interval (a to e) that `value` falls in, given four increasing edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


def fresh_task(n_prompts: int) -> Task:
    task = make_ioi_task(model, n_prompts, seed=0)
    return Task(task.clean_tokens.to(device), task.corrupt_tokens.to(device), task.answers.to(device), task.metric)


# Q1: the toy at x = 2.
toy2 = toy_estimates(t.tensor(2.0), t.tensor(0.0))
right = {name for name in ["atp", "graddrop"] if abs(toy2[name] - toy2["exact"]) < 1e-6}
q1 = "both" if len(right) == 2 else right.pop() if right else "neither"

# Q2: AtP* at threshold 0.3.
q2 = nodes_for_full_recall(atp_star, exact, 0.3)

# Q3: query-node Pearson r on 128 prompts.
task128 = fresh_task(128)
clean128, corrupt128 = cache_nodes(model, task128.clean_tokens), cache_nodes(model, task128.corrupt_tokens)
exact128 = exact_node_effects(model, task128, clean128, corrupt128).cpu()
atp128 = atp_estimates(clean128, corrupt128, node_gradients(model, task128)).mean(-1).cpu()
q3 = t.corrcoef(t.stack([atp128[0].flatten(), exact128[0].flatten()]))[0, 1].item()
del clean128, corrupt128

# Q4: the QK fix on 16 prompts.
task16 = fresh_task(16)
clean16, corrupt16 = cache_nodes(model, task16.clean_tokens), cache_nodes(model, task16.corrupt_tokens)
exact16 = exact_node_effects(model, task16, clean16, corrupt16).cpu()
grads16 = node_gradients(model, task16)
cost16 = {
    "AtP": nodes_for_full_recall(atp_estimates(clean16, corrupt16, grads16).mean(-1).cpu(), exact16, THRESHOLD),
    "AtP + QK fix": nodes_for_full_recall(atp_qk_fixed(clean16, corrupt16, grads16).mean(-1).cpu(), exact16, THRESHOLD),
}
q4 = cost16["AtP"] - cost16["AtP + QK fix"]

# Q5: 60 groups of 500, bisect the most extreme.
generator = t.Generator().manual_seed(1)
groups500 = []
for _ in range(60):
    members = remainder[t.randperm(len(remainder), generator=generator)[:500]]
    groups500.append([(i // d_mlp, i % d_mlp) for i in members.tolist()])
effects500 = group_effects(model, ioi, groups500).cpu()
worst500 = int(effects500.abs().argmax())
found500, q5 = bisect_group(groups500[worst500], lambda group: group_effects(model, ioi, [group]).item(), threshold=0.1)

print(f"Q1: at x = 2, exact {toy2['exact']:+.1f}, AtP {toy2['atp']:+.1f}, GradDrop {toy2['graddrop']:.1f} -> {q1}")
print(f"Q2: AtP* verifications at threshold 0.3: {q2} ({int((exact.abs() > 0.3).sum())} important nodes)")
print(f"Q3: query-node Pearson r on 128 prompts: {q3:.3f}")
print(f"Q4: 16 prompts, verifications for full recall: {cost16} ({int((exact16.abs() > THRESHOLD).sum())} important) -> saving {q4:+d}")
print(f"Q5: most extreme group of 500: {effects500[worst500]:+.3f}; bisection used {q5} group patches, found "
      + ", ".join(f"L{l}N{i} ({e:+.3f})" for (l, i), e in found500))
assert q1 == quiz.questions["Q1"].key
assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key
assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key
assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key
assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key
print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How much could the neuron search have missed?

Kramár et al. bound the false negatives of a verified search by **sampling random subsets** of the unverified nodes and patching each subset whole. Here is the simplest version of
that argument, for the 30 groups of 1,000 from section 4️⃣.

Suppose effects add up, with no cancellation inside a group. Then a group containing a neuron with effect $c$ has a group effect of at least about $|c|$. So if every sampled group
stayed below $B = \max |\text{group effect}|$, any neuron with $|c| > B$ must have been in none of them. A given unverified neuron is in one random group of $k$ out of $n$ with
probability $k / n$, so it escapes all $m$ groups with probability $(1 - k/n)^m$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `subset_sampling_bound`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return `(bound, coverage)`: `bound` is the largest absolute sampled group effect, and `coverage` is the probability that a given unverified neuron was in at least one of the
`len(effects_sampled)` groups of size `k`, drawn from `n_unverified` neurons. Read it as: "with probability `coverage`, a given neuron with an effect above `bound` would have been
caught, if effects add up".
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def subset_sampling_bound(effects_sampled: Tensor, n_unverified: int, k: int) -> tuple[float, float]:
    """(largest |sampled group effect|, probability that a given unverified neuron was in at least one sampled group)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    bound = effects_sampled.abs().max().item()
    coverage = 1 - (1 - k / n_unverified) ** len(effects_sampled)
    return bound, coverage
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_subset_sampling_bound(subset_sampling_bound)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The probability of being *missed* by one group is $1 - k/n$, by all $m$ groups $(1 - k/n)^m$. Coverage is one minus that.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

bound, coverage = subset_sampling_bound(remainder_effects, len(remainder), GROUP_SIZE)
(l1_layer, l1_idx), l1_effect = found[0]
print(f"bound {bound:.3f}, coverage {coverage:.2f}: any single neuron with |effect| > {bound:.3f} would have been caught "
      f"with probability {coverage:.2f}")
print(f"L{l1_layer}N{l1_idx} has |effect| {abs(l1_effect):.3f}: below the bound, and it was caught because its group stood out")
print(f"Groups of {GROUP_SIZE} needed for 95% coverage: "
      f"{math.ceil(math.log(0.05) / math.log(1 - GROUP_SIZE / len(remainder)))}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The largest of the 30 group effects is 0.426, and a given unverified neuron was in at least one of the 30 groups with probability 0.56. So the honest
statement is weak: "a neuron with an effect above 0.43 would have been caught with probability 0.56, if effects add up". L1N79 (0.32) is below that bound, and we found it
only because its group stood out from the others.

To push coverage to 95% with groups of 1,000 you would need 109 groups. Smaller groups give a tighter bound per group but need even more of them. This is why the paper
combines subset sampling with the AtP\* scores rather than using it alone.
</details>

## Correct AtP with a few exact patches

AtP's errors on IOI were a roughly constant offset per node. That suggests a cheap fix: exactly patch the top $m$ nodes AtP
ranks, fit a per-layer correction $\text{exact} \approx a_\ell \cdot \text{AtP} + b_\ell$ from those $m$, apply it to every other node of the layer, and measure how much the error
on the rest drops. Try $m = 20, 50, 100$ on the 576 attention nodes, where you have the exact answer for all of them. Does the correction help recall, or only the values?

## GradDrop where cancellation does happen

On IOI, gradient dropping contributed little beyond the per-prompt absolute-value aggregation. Can you find a task or model where it matters? Some ideas:

- Larger models, where more layers means more paths and more opportunities for cancellation (try `gpt2-medium` on IOI; exact patching of all attention nodes is still feasible).
- Tasks with known backup or self-repair behaviour: in [8.1] you saw name movers being compensated by backup heads, which is a natural source of cancelling indirect effects.
- Compare AtP*'s recall with and without dropping on each, as in the ablation table.

## AtP* with edges

[8.2] extended attribution patching from nodes to edges (EAP). Does the QK fix carry over to edges into query and key inputs? Implement it for EAP and check whether it changes the
circuits that EAP finds on IOI.

## What this lesson doesn't show

- **One model, one task.** Everything here is GPT-2 Small on IOI with 64 prompts. The paper's evaluation uses Pythia models up to 12B parameters and several tasks, where
  GradDrop contributes more than it does here.
- **Nodes, not edges.** The 576 nodes are whole query, key, value and output tensors of a head across all positions. Per-position nodes or edges would give a different ranking.
- **The bound assumes additivity.** The subset-sampling coverage only holds if a group's effect is at least as large as its largest member's. Cancellation inside a group breaks
  it, and section 4️⃣ showed groups of 1,000 already have a wide spread.

## Further reading

- Kramár, Lieberum, Shah & Nanda (2024), [*AtP\*: An efficient and scalable method for localizing LLM behaviour to components*](https://arxiv.org/abs/2403.00745). The paper this section follows; section 3 describes the failure modes and fixes, section 4 the evaluation on Pythia models.
- Neel Nanda (2023), [*Attribution Patching: Activation Patching At Industrial Scale*](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching). The original blog post introducing attribution patching.
- Syed, Rager & Conmy (2023), [*Attribution Patching Outperforms Automated Circuit Discovery*](https://arxiv.org/abs/2310.10348). Edge attribution patching, which you implemented in [8.2].
- Hanna, Pezzelle & Belinkov (2024), [*Have Faith in Faithfulness*](https://arxiv.org/abs/2403.17806). EAP-IG, another way of reducing the linear approximation's errors.
'''
