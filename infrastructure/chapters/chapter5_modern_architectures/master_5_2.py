# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "Route and admit tokens causally",
        "icon": "1-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Build experts and router objectives",
        "icon": "2-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Compose and interrogate a sparse decoder",
        "icon": "3-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Test the specialization hypothesis",
        "icon": "4-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Look inside a real MoE",
        "icon": "5-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Held-out Quiz",
        "icon": "bullseye",
        "subtitle": ""
    },
    {
        "title": "Bonus",
        "icon": "star",
        "subtitle": ""
    }
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.2] Mixture of Experts from Scratch
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-1.png" width="350">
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
We'll train two small mixture-of-experts models on the same task. In one, the router has collapsed: it sends every token to a single expert, and 62.5% of the tokens are dropped for lack of room. In the other, the load is balanced. Both get about 99% of the test set right (0.997 against 0.994).

So accuracy can't tell a collapsed router from a healthy one. Can anything? We'll try the most direct test: remove an expert and see what breaks. In these models, almost nothing does (the preferred expert costs 1.4 points of accuracy on average).
To find out whether that means the experts aren't specialised or the measurement is blind, we'll build a model where we know they are, plant the answer, and run the same ablation on it.

The toy is a 1-layer decoder with 3 experts on a mixed-operation task over five values (copy, add one, subtract one), trained for 180 steps on each of 3 seeds. The router, capacity, dispatch and both router losses are yours to build, test and then use.

**In this section you will:**

- build a top-k router, finite capacity, dispatch and combine, and the load-balancing and z-losses;
- train the four aux/z conditions over three seeds and find that accuracy is the same whether routing is balanced or collapsed;
- find that ablating an expert shows almost nothing in those models, then plant specialists by hand and watch the same ablation show a drop of about 1.0;
- measure what the router's choices can and cannot tell you, with a probe and an expert-permutation control.
- read the routes of a real 32-expert MoE (Granite-3.1 1B-A400M) on code, prose and sums, and remove its experts with random experts as the control.

**Prerequisites:** [1.1] Transformers from Scratch and [5.1] Gemma from Scratch.

**Setup:** the toy parts (1️⃣ to 4️⃣) run on CPU in about 30 seconds, with no downloads. Part 5 downloads a 2.7 GB model and runs in about 3 GB of GPU memory in under a minute (on CPU it works, but takes a few minutes).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Route and admit tokens causally

> ##### Learning Objectives
>
> - Implement Switch top-1 probability gates and normalized top-k with portable ties.
> - Allocate per-sequence causal capacity and preserve activation/gate gradients through dispatch and combination.

### 2️⃣ Build experts and router objectives

> ##### Learning Objectives
>
> - Implement independent expert MLPs and the complete sparse layer.
> - Separate load-balancing, z-loss and signed paired factorial effects.

### 3️⃣ Compose and interrogate a sparse decoder

> ##### Learning Objectives
>
> - Compose blocks, cache validation and greedy generation, keeping finite-capacity boundaries explicit.
> - Build exact mixed streams, hide current operation tokens from probes and test expert permutation/interventions.

### 4️⃣ Test the specialization hypothesis

> ##### Learning Objectives
>
> - Train paired aux/z conditions over three seeds and compare accuracy with load balance.
> - Measure what removing or forcing an expert does, and why accuracy alone cannot certify routing health.
> - Build a planted-specialist control where ablation must show an effect, and put it on the same axes as the trained models.

### 5️⃣ Look inside a real MoE

> ##### Learning Objectives
>
> - Read a trained router's choices with a forward hook, and compare expert usage across kinds of text.
> - Remove experts from a real model and measure the loss, with random experts as the control.

### 🎯 Held-out Quiz

Predict two ablations on the real model you haven't run, then check them.

### ☆ Bonus

Use the limitations and original papers to propose a discriminating follow-up.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Run the cell below once. The toy parts in 1️⃣ to 4️⃣ use the CPU; Part 5 loads a real model on the GPU if there is one.
'''

# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import itertools
import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import Image, display

chapter = "chapter5_modern_architectures"
section = "part2_mixture_of_experts"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_mixture_of_experts.tests as tests
from part2_mixture_of_experts.utils import (
    PLANTED_OPERATION_DIMS,
    restrict_planted_shortcuts,
    measure_model,
    render_accuracy_hides_routing,
    sequence_signatures,
    operation_rows,
    BOS_TOKEN,
    REGIME_TOKEN_OFFSET,
    DATA_TOKEN_OFFSET,
    REGIME_NAMES,
    VALUE_COUNT,
    VOCAB_SIZE,
    TASK_EVALUATOR_SUPPORT,
    TASK_CHANCE_ACCURACY,
    ROUTER_PROBE_CHANCE_ACCURACY,
    RouterOutput,
    CapacityState,
    MoEForwardOutput,
    MoEConfig,
    ModelOutput,
    TrainingConfig,
    TrainingTrace,
    MixedSequenceStreams,
    CausalInterventionResult,
    SignatureResult,
    CausalSelfAttention,
    sinusoidal_position_table,
    next_token_accuracy,
    normalized_router_entropy,
    normalized_load_entropy,
    router_logit_rms,
    router_log_partition_rms,
    build_disjoint_mixed_streams,
    DenseTransformerBlock,
    DenseTransformer,
    train_dense_model,
    routing_by_regime,
    evaluate_sparse,
    count_parameters,
    clone_factorial_models,
    measured_compute_accounting,
    run_cpu_experiment,
    render_signature_result,
)

if MAIN:
    t.set_num_threads(min(4, t.get_num_threads()))
device = t.device("cpu")
if MAIN:
    print(f"PyTorch {t.__version__}; toy device = {device} (Part 5 uses a GPU if there is one)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Route and admit tokens causally
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Cold Open: a top-1 gate must still train its router

For logits `[log(0.6), log(0.3), log(0.1)]`, top-2 selects experts 0 and 1.
Our top-k convention renormalizes their gates to `[2/3, 1/3]`. Switch top-1
instead keeps the selected full-softmax probability `0.6`: the expert's
contribution is `0.6 * expert_0(x)`. Its task-loss derivative reaches the router
through an ordinary softmax derivative.

Normalizing a single retained probability to one would erase this gradient.
We do not use a straight-through estimator. Expert selection itself remains
discrete; the gradient differentiates the selected probability, not argmax.
Equal logits choose the lower expert index, so ties have a portable meaning.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 1 - implement deterministic `topk_router`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 18 minutes on this exercise.
> ```

Return full probabilities, deterministic top-k indices, selected affinities,
and retained gates. Use the selected probability for top-1; normalize only
when selecting more than one expert.

<details><summary>Expected output</summary>

For probabilities `[0.6, 0.3, 0.1]`: top-1 gate is `0.6`, top-2 gates are
`[2/3, 1/3]`, and the task-loss router gradient is nonzero. Ties resolve to the
lower expert index.

</details>
<details><summary>Help</summary>

Use stable descending `argsort` for indices and `gather` for probabilities.
Do not detach selected probabilities or normalize the single gate to one.

</details>
<details><summary>Interpretation</summary>

Sparse selection and a task-loss gradient can coexist. The Switch convention
makes the selected expert's contribution depend on router confidence.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** For router probabilities [0.6, 0.3, 0.1], what gate value does top-1 routing give the chosen expert, and does the task loss reach the router through it?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def topk_router(router_logits: t.Tensor, top_k: int) -> RouterOutput:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def topk_router(router_logits: t.Tensor, top_k: int) -> RouterOutput:
    """Softmax router with portable ties and paper-faithful Switch top-1 gates.

    Equal affinities are resolved by the lower expert index. Switch top-1 uses
    the selected probability directly, so the task loss has an ordinary router
    gradient. For ``top_k > 1`` the retained probabilities are normalized over
    the selected experts, matching this section's explicit top-k convention.
    """

    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape (tokens, experts).")
    if not 1 <= top_k <= router_logits.shape[-1]:
        raise ValueError("top_k must lie between one and the number of experts.")
    probabilities = router_logits.softmax(dim=-1)
    ranked_indices = t.argsort(router_logits, dim=-1, descending=True, stable=True)
    topk_indices = ranked_indices[:, :top_k]
    topk_affinities = probabilities.gather(-1, topk_indices)
    if top_k == 1:
        topk_gates = topk_affinities
    else:
        topk_gates = topk_affinities / topk_affinities.sum(dim=-1, keepdim=True)
    return RouterOutput(
        router_logits,
        probabilities,
        topk_indices,
        topk_affinities,
        topk_gates,
    )
# END SOLUTION

# HIDE
if MAIN:
    tests.test_topk_router_exact(topk_router)
# END HIDE
# HIDE
if MAIN:
    tests.test_topk_router_ties_are_portable_and_switch_top1_has_task_gradient(topk_router)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 2 - allocate a causal capacity ledger

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 22 minutes on this exercise.
> ```

For each sequence, allocate `ceil(capacity_factor * active_assignments /
number_of_experts)` slots per expert. Visit positions and selected experts
left-to-right, dropping assignments once that expert's quota is full. Keep
requested counts, retained counts, slots, and drop fraction explicit.

<details><summary>Expected output</summary>

The hand-computed ledger has capacity 2, requested counts `[3,3,2]`, retained
counts `[2,2,2]`, and two drops. Its slots are
`[[0,0],[1,0],[-1,1],[1,-1]]`. Altering a later affinity cannot evict an
already admitted earlier assignment. Empty and masked rows remain valid.

</details>
<details><summary>Help</summary>

Maintain a counter per expert and sequence. Affinities are part of the router
record but do not rank admission here. A global affinity sort would allow
future token identity to change an earlier decoder output.

</details>
<details><summary>Interpretation</summary>

This preserves earlier outputs when later identities change within a fixed
structural mask and sequence length. Extending that length changes the quota;
finite-capacity chunked and full-sequence execution need not agree. Use
unbounded capacity for exact cached generation. This per-sequence teaching
policy differs from production batch-level expert dispatch.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** One sequence sends three successive tokens to expert 0 with capacity 1. Which token is kept, and does a later token with a higher affinity change that?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def compute_capacity_state(
#     topk_indices, topk_affinities, n_experts, capacity_factor, token_mask=None
# ):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def compute_capacity_state(
    topk_indices: t.Tensor,
    topk_affinities: t.Tensor,
    n_experts: int,
    capacity_factor: float | None,
    token_mask: t.Tensor | None = None,
) -> CapacityState:
    """Assign bounded slots independently per sequence and left-to-right.

    A token competes only with earlier assignments from its own sequence. Each
    sequence gets a fixed quota from its structural active-token mask, and
    assignments are admitted left-to-right. Future token identities and
    unrelated batch rows therefore cannot change an earlier decision. A 2D
    input is treated as one sequence; decoder calls use 3D inputs. ``None`` or
    infinity disables dropping while preserving the ledger.
    """

    if topk_indices.shape != topk_affinities.shape or topk_indices.ndim not in (2, 3):
        raise ValueError(
            "indices and affinities must share shape (sequence, top_k) or "
            "(batch, sequence, top_k)."
        )
    squeeze_batch = topk_indices.ndim == 2
    if squeeze_batch:
        topk_indices = topk_indices.unsqueeze(0)
        topk_affinities = topk_affinities.unsqueeze(0)
    batch, sequence, top_k = topk_indices.shape
    if token_mask is None:
        token_mask = t.ones((batch, sequence), dtype=t.bool, device=topk_indices.device)
    elif squeeze_batch and token_mask.ndim == 1:
        token_mask = token_mask.unsqueeze(0)
    if token_mask.shape != (batch, sequence):
        raise ValueError("token_mask must match the batch and sequence axes.")
    if capacity_factor is not None and capacity_factor <= 0:
        raise ValueError("capacity_factor must be positive or None.")

    del topk_affinities  # Decoder admission order never depends on affinity.
    slot_indices = t.full_like(topk_indices, -1)
    requested_counts = t.zeros(n_experts, dtype=t.long, device=topk_indices.device)
    kept_counts = t.zeros_like(requested_counts)
    max_capacity = 0
    unbounded = capacity_factor is None or math.isinf(capacity_factor)
    for row in range(batch):
        active_assignments = int(token_mask[row].sum().item()) * top_k
        row_capacity = (
            active_assignments
            if unbounded
            else math.ceil(capacity_factor * active_assignments / n_experts)
        )
        max_capacity = max(max_capacity, row_capacity)
        row_kept = t.zeros(n_experts, dtype=t.long, device=topk_indices.device)
        for position in range(sequence):
            if not bool(token_mask[row, position]):
                continue
            for rank in range(top_k):
                expert = int(topk_indices[row, position, rank])
                requested_counts[expert] += 1
                if unbounded or int(row_kept[expert]) < row_capacity:
                    slot_indices[row, position, rank] = row_kept[expert]
                    row_kept[expert] += 1
                    kept_counts[expert] += 1

    keep_mask = slot_indices.ge(0)
    requested_total = int(requested_counts.sum().item())
    kept_total = int(kept_counts.sum().item())
    dropped_count = requested_total - kept_total
    dropped_fraction = 0.0 if requested_total == 0 else dropped_count / requested_total
    if squeeze_batch:
        slot_indices = slot_indices.squeeze(0)
        keep_mask = keep_mask.squeeze(0)
    return CapacityState(
        capacity=max_capacity,
        slot_indices=slot_indices,
        keep_mask=keep_mask,
        requested_counts=requested_counts,
        kept_counts=kept_counts,
        dropped_count=dropped_count,
        dropped_fraction=dropped_fraction,
    )
# END SOLUTION

# HIDE
if MAIN:
    tests.test_capacity_ledger_exact(compute_capacity_state)
# END HIDE
# HIDE
if MAIN:
    tests.test_capacity_is_left_to_right_and_handles_partial_masked_and_empty_batches(compute_capacity_state)
# END HIDE
# HIDE
if MAIN:
    tests.test_capacity_is_prefix_and_batch_invariant(compute_capacity_state)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 3 - dispatch tokens and combine expert outputs

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Pack retained token copies into `(experts, capacity, d_model)`, then scatter weighted outputs back. Do not renormalize after overflow.

<details><summary>Expected output</summary>

```text
manual combined outputs match exactly
activation gradient norm > 0 and gate gradient norm > 0
All dispatch/combine tests passed!
```

</details>

<details><summary>Help</summary>

Recover token IDs from flat assignment IDs with integer division by `top_k`. `index_add` combines multiple retained routes without overwriting them.

</details>

<details><summary>Interpretation</summary>

Dispatch is not bookkeeping around the method; it is the sparse computation. The gradient test rules out an implementation that gets the forward values right by detaching the token
or gate path.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** If capacity drops a token completely, what does that token contribute to the combined output, and does it still receive a gradient?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def dispatch_tokens(token_activations, topk_indices, capacity, n_experts):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def dispatch_tokens(
    token_activations: t.Tensor,
    topk_indices: t.Tensor,
    capacity: CapacityState,
    n_experts: int,
) -> t.Tensor:
    """Pack activations into independent per-sequence expert buffers."""

    squeeze_batch = token_activations.ndim == 2
    if squeeze_batch:
        token_activations = token_activations.unsqueeze(0)
        topk_indices = topk_indices.unsqueeze(0)
        keep_mask = capacity.keep_mask.unsqueeze(0)
        slot_indices = capacity.slot_indices.unsqueeze(0)
    elif token_activations.ndim == 3:
        keep_mask = capacity.keep_mask
        slot_indices = capacity.slot_indices
    else:
        raise ValueError(
            "token_activations must have shape (sequence, d_model) or "
            "(batch, sequence, d_model)."
        )
    if topk_indices.shape[:2] != token_activations.shape[:2]:
        raise ValueError("router and activation batch/sequence axes do not match.")
    batch, _, d_model = token_activations.shape
    dispatched = token_activations.new_zeros(
        batch,
        n_experts,
        capacity.capacity,
        d_model,
    )
    rows, positions, ranks = t.nonzero(keep_mask, as_tuple=True)
    experts = topk_indices[rows, positions, ranks]
    slots = slot_indices[rows, positions, ranks]
    dispatched[rows, experts, slots] = token_activations[rows, positions]
    return dispatched.squeeze(0) if squeeze_batch else dispatched
# END SOLUTION


# EXERCISE
# def combine_expert_outputs(expert_outputs, topk_indices, topk_gates, capacity):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def combine_expert_outputs(
    expert_outputs: t.Tensor,
    topk_indices: t.Tensor,
    topk_gates: t.Tensor,
    capacity: CapacityState,
) -> tuple[t.Tensor, t.Tensor]:
    """Scatter weighted expert outputs back to independent sequences."""

    squeeze_batch = topk_indices.ndim == 2
    if squeeze_batch:
        expert_outputs = expert_outputs.unsqueeze(0)
        topk_indices = topk_indices.unsqueeze(0)
        topk_gates = topk_gates.unsqueeze(0)
        keep_mask = capacity.keep_mask.unsqueeze(0)
        slot_indices = capacity.slot_indices.unsqueeze(0)
    elif topk_indices.ndim == 3 and expert_outputs.ndim == 4:
        keep_mask = capacity.keep_mask
        slot_indices = capacity.slot_indices
    else:
        raise ValueError("batched router and expert tensors must have compatible ranks.")
    batch, sequence, _ = topk_indices.shape
    d_model = expert_outputs.shape[-1]
    combined = expert_outputs.new_zeros(batch * sequence, d_model)
    combined_weight = expert_outputs.new_zeros(batch * sequence)
    rows, positions, ranks = t.nonzero(keep_mask, as_tuple=True)
    experts = topk_indices[rows, positions, ranks]
    slots = slot_indices[rows, positions, ranks]
    gates = topk_gates[rows, positions, ranks]
    token_ids = rows * sequence + positions
    selected = expert_outputs[rows, experts, slots] * gates[:, None]
    combined.index_add_(0, token_ids, selected)
    combined_weight.index_add_(0, token_ids, gates)
    combined = combined.reshape(batch, sequence, d_model)
    combined_weight = combined_weight.reshape(batch, sequence)
    if squeeze_batch:
        return combined.squeeze(0), combined_weight.squeeze(0)
    return combined, combined_weight
# END SOLUTION

# HIDE
if MAIN:
    tests.test_dispatch_and_combine_manual(dispatch_tokens, combine_expert_outputs)
# END HIDE
# HIDE
if MAIN:
    tests.test_dispatch_and_combine_preserve_activation_and_gate_gradients(dispatch_tokens, combine_expert_outputs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

Implement Switch top-1 probability gates and normalized top-k with portable ties. Allocate per-sequence causal capacity and preserve activation/gate gradients through dispatch and
combination.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Build experts and router objectives
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 4 - implement independent expert MLPs

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.
> ```

Build one two-layer GELU MLP per expert and apply expert `e` only to dispatch buffer `e`.

<details><summary>Expected output</summary>

```text
output shape equals input shape
expert parameters have different storage
input gradients are nonzero
```

</details>

<details><summary>Help</summary>

Use a `ModuleList` of separately constructed `Sequential` modules. Repeating one module reference would share parameters.

</details>

<details><summary>Interpretation</summary>

Sparse activation does not imply shared weights. Independent expert parameters are the source of the MoE's larger total parameter count.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class ExpertMLPs(nn.Module):
#     def __init__(self, n_experts, d_model, d_expert):
#         super().__init__()
#         raise NotImplementedError()

#     def forward(self, dispatched):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class ExpertMLPs(nn.Module):
    """A bank of independent two-layer GELU experts."""

    def __init__(self, n_experts: int, d_model: int, d_expert: int):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_expert),
                    nn.GELU(),
                    nn.Linear(d_expert, d_model),
                )
                for _ in range(n_experts)
            ]
        )

    def forward(self, dispatched: t.Tensor) -> t.Tensor:
        if dispatched.ndim == 3 and dispatched.shape[0] == len(self.experts):
            return t.stack([expert(dispatched[index]) for index, expert in enumerate(self.experts)])
        if dispatched.ndim == 4 and dispatched.shape[1] == len(self.experts):
            return t.stack(
                [expert(dispatched[:, index]) for index, expert in enumerate(self.experts)],
                dim=1,
            )
        raise ValueError(
            "The dispatched tensor must have shape (experts, capacity, d_model) "
            "or (batch, experts, capacity, d_model)."
        )
# END SOLUTION

# HIDE
if MAIN:
    tests.test_expert_mlps_are_independent_and_differentiable(ExpertMLPs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 - implement load balancing, z-loss, and paired effects

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 24 minutes on this exercise.
> ```

Implement the Switch-style soft-importance times detached hard-load loss, squared log-partition z-loss, and signed effects for the paired 2x2 experiment. A main effect is
`mean(with factor) - mean(without factor)` within one shared initialization.

<details><summary>Expected output</summary>

```text
balanced aux loss = 1; collapsed aux loss > 2.8
aux gradient lowers the overloaded expert and raises unused experts
common +10 logit shift strongly increases z-loss
one z-loss gradient step lowers log-partition RMS without changing a uniform softmax
paired aux effect = 5, z effect = 3, interaction = 2
```

</details>

<details><summary>Help</summary>

Detach the hard assignment fraction but not soft importance. For the factorial contrast, average the two within-z and within-no-z differences. Do not compare unrelated runs.

</details>

<details><summary>Interpretation</summary>

Load balancing changes relative expert use. z-loss penalizes absolute `logsumexp(router_logits)` scale even when a common logit shift leaves softmax routing unchanged. The
signature reports both paired effects directly.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Which has the larger load-balancing loss, a balanced router or a collapsed one, and which loss changes if you add one constant to every expert logit?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def load_balancing_loss(router_probabilities, topk_indices, token_mask=None):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def load_balancing_loss(
    router_probabilities: t.Tensor,
    topk_indices: t.Tensor,
    token_mask: t.Tensor | None = None,
) -> t.Tensor:
    """Switch-style product of soft importance and hard assignment frequency."""

    if router_probabilities.ndim != 2 or topk_indices.ndim != 2:
        raise ValueError("router inputs must have shapes (tokens, experts) and (tokens, top_k).")
    n_tokens, n_experts = router_probabilities.shape
    if token_mask is None:
        token_mask = t.ones(n_tokens, dtype=t.bool, device=router_probabilities.device)
    probabilities = router_probabilities[token_mask]
    assignments = topk_indices[token_mask]
    if probabilities.numel() == 0:
        return router_probabilities.sum() * 0
    importance = probabilities.mean(dim=0)
    load = F.one_hot(assignments, num_classes=n_experts).float().mean(dim=(0, 1))
    return n_experts * (importance * load.detach()).sum()
# END SOLUTION


# EXERCISE
# def router_z_loss(router_logits, token_mask=None):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def router_z_loss(router_logits: t.Tensor, token_mask: t.Tensor | None = None) -> t.Tensor:
    """Penalize large router log-partition values without changing routing semantics."""

    if token_mask is None:
        token_mask = t.ones(router_logits.shape[0], dtype=t.bool, device=router_logits.device)
    active = router_logits[token_mask]
    if active.numel() == 0:
        return router_logits.sum() * 0
    return t.logsumexp(active, dim=-1).square().mean()
# END SOLUTION


# EXERCISE
# def paired_factorial_effects(condition_values):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def paired_factorial_effects(condition_values: dict[str, float]) -> dict[str, float]:
    """Signed within-initialization effects for the 2x2 aux/z design.

    Main effects are ``mean(with factor) - mean(without factor)``. The
    interaction is the aux effect with z minus the aux effect without z.
    """

    required = {"aux+z", "aux-only", "z-only", "neither"}
    if set(condition_values) != required:
        raise ValueError(f"condition_values must have exactly {sorted(required)}.")
    aux_z = float(condition_values["aux+z"])
    aux_only = float(condition_values["aux-only"])
    z_only = float(condition_values["z-only"])
    neither = float(condition_values["neither"])
    return {
        "aux_main_effect": 0.5 * ((aux_z - z_only) + (aux_only - neither)),
        "z_main_effect": 0.5 * ((aux_z - aux_only) + (z_only - neither)),
        "aux_z_interaction": (aux_z - z_only) - (aux_only - neither),
    }
# END SOLUTION

# HIDE
if MAIN:
    tests.test_router_losses_have_semantic_controls(load_balancing_loss, router_z_loss)
# END HIDE
# HIDE
if MAIN:
    tests.test_paired_factorial_effects_are_signed_with_minus_without(paired_factorial_effects)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 6 - assemble the sparse MoE layer

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

Compose router, capacity, dispatch, expert computation, combination, auxiliary losses, forced routing, and ablation. Return the full debug surface.

<details><summary>Expected output</summary>

```text
unbounded top-2 output matches a token-by-token oracle
finite biased top-1 exposes dropped tokens
top-1 task path gives nonzero router-weight gradients
```

</details>

<details><summary>Help</summary>

Pass `route.topk_affinities` to capacity and `route.topk_gates` to combine. Flatten only inside the MoE layer.

</details>

<details><summary>Interpretation</summary>

The brute-force oracle protects routing semantics; the task-gradient test proves the top-1 router can learn even when both explicit router regularizers are zero.

</details>



After your implementation passes, the code cell prints one complete overflow ledger: hard routes, requested and kept counts, dropped assignments, and the per-token combined weight.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Two six-token sequences all prefer expert 0 and capacity_factor is 1. How many tokens does that expert keep, and what fraction is dropped?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class SparseMoE(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         raise NotImplementedError()

#     def forward(
#         self,
#         hidden,
#         *,
#         token_mask=None,
#         capacity_factor=None,
#         force_expert=None,
#         ablate_experts=(),
#     ):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class SparseMoE(nn.Module):
    """Top-k sparse expert layer with explicit dispatch and capacity accounting."""

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.router = nn.Linear(config.d_model, config.n_experts)
        self.expert_mlps = ExpertMLPs(config.n_experts, config.d_model, config.d_expert)
        with t.no_grad():
            self.router.bias.zero_()
            self.router.bias[0] = config.router_bias_init

    def forward(
        self,
        hidden: t.Tensor,
        *,
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        force_expert: int | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> MoEForwardOutput:
        batch, sequence, d_model = hidden.shape
        flat_hidden = hidden.reshape(batch * sequence, d_model)
        flat_mask = None if token_mask is None else token_mask.reshape(-1).bool()
        logits = self.router(flat_hidden)
        if force_expert is not None:
            if not 0 <= force_expert < self.config.n_experts:
                raise ValueError("force_expert is outside the expert range.")
            logits = t.full_like(logits, -30.0)
            logits[:, force_expert] = 30.0
        route = topk_router(logits, self.config.top_k)
        factor = self.config.capacity_factor if capacity_factor is None else capacity_factor
        routed_indices = route.topk_indices.reshape(batch, sequence, -1)
        routed_affinities = route.topk_affinities.reshape(batch, sequence, -1)
        ledger = compute_capacity_state(
            routed_indices,
            routed_affinities,
            self.config.n_experts,
            factor,
            None if flat_mask is None else flat_mask.reshape(batch, sequence),
        )
        dispatched = dispatch_tokens(hidden, routed_indices, ledger, self.config.n_experts)
        expert_outputs = self.expert_mlps(dispatched)
        for expert in ablate_experts:
            if not 0 <= expert < self.config.n_experts:
                raise ValueError("An ablated expert index is outside the expert range.")
            expert_outputs[:, expert] = 0  # (batch, experts, capacity, d_model): the expert axis is 1, not 0
        combined, combined_weight = combine_expert_outputs(
            expert_outputs,
            routed_indices,
            route.topk_gates.reshape(batch, sequence, -1),
            ledger,
        )
        return MoEForwardOutput(
            output=combined,
            router=RouterOutput(
                route.logits.reshape(batch, sequence, -1),
                route.probabilities.reshape(batch, sequence, -1),
                route.topk_indices.reshape(batch, sequence, -1),
                route.topk_affinities.reshape(batch, sequence, -1),
                route.topk_gates.reshape(batch, sequence, -1),
            ),
            capacity=ledger,
            combined_weight=combined_weight,
            load_balancing_loss=load_balancing_loss(route.probabilities, route.topk_indices, flat_mask),
            router_z_loss=router_z_loss(route.logits, flat_mask),
        )
# END SOLUTION

# HIDE
if MAIN:
    tests.test_sparse_moe_matches_unbounded_bruteforce(SparseMoE)
# END HIDE
# HIDE
if MAIN:
    tests.test_capacity_drop_accounting_is_visible(SparseMoE)
# END HIDE
# HIDE
if MAIN:
    tests.test_ablating_an_expert_removes_only_that_experts_tokens(SparseMoE)
# END HIDE
# HIDE
if MAIN:
    tests.test_top1_sparse_moe_language_path_reaches_router(SparseMoE)
# END HIDE

# HIDE
if MAIN:
    overflow_demo = SparseMoE(
        MoEConfig(d_model=8, n_heads=2, d_expert=12, router_bias_init=20)
    ).eval()
# END HIDE
# HIDE
if MAIN:
    overflow_output = overflow_demo(t.zeros(2, 6, 8), capacity_factor=1.0)
# END HIDE
# HIDE
if MAIN:
    print({
        "top1_experts": overflow_output.router.topk_indices[..., 0].tolist(),
        "requested_counts": overflow_output.capacity.requested_counts.tolist(),
        "kept_counts": overflow_output.capacity.kept_counts.tolist(),
        "dropped_count": overflow_output.capacity.dropped_count,
        "combined_weight": overflow_output.combined_weight.tolist(),
    })
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

Implement independent expert MLPs and the complete sparse layer. Separate load-balancing, z-loss and signed paired factorial effects.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Compose and interrogate a sparse decoder
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 - compose one pre-norm MoE decoder block

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Apply supplied causal attention with its residual, then your normalized sparse MoE with a second residual. Return the attention cache and MoE diagnostics.

<details><summary>Expected output</summary>

```text
block output and MoE output preserve `(batch, sequence, d_model)`
cache shape is `(batch, heads, sequence, head_dim)`
```

</details>

<details><summary>Help</summary>

Keep attention and MoE layer norms separate. The residual path belongs to the block, not `SparseMoE`.

</details>

<details><summary>Interpretation</summary>

This deliberately stops before cache orchestration. Splitting the old oversized exercise gives immediate feedback on block composition before model-level validation.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class MoETransformerBlock(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         raise NotImplementedError()

#     def forward(self, hidden, *, past_kv=None, token_mask=None, capacity_factor=None, force_expert=None, ablate_experts=()):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class MoETransformerBlock(nn.Module):
    def __init__(self, config: MoEConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.moe_norm = nn.LayerNorm(config.d_model)
        self.moe = SparseMoE(config)

    def forward(
        self,
        hidden: t.Tensor,
        *,
        past_kv: tuple[t.Tensor, t.Tensor] | None = None,
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        force_expert: int | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> tuple[t.Tensor, tuple[t.Tensor, t.Tensor], MoEForwardOutput]:
        attention_output, cache = self.attention(self.attention_norm(hidden), past_kv)
        hidden = hidden + attention_output
        moe_output = self.moe(
            self.moe_norm(hidden),
            token_mask=token_mask,
            capacity_factor=capacity_factor,
            force_expert=force_expert,
            ablate_experts=ablate_experts,
        )
        return hidden + moe_output.output, cache, moe_output
# END SOLUTION

# HIDE
if MAIN:
    tests.test_moe_transformer_block_shapes(MoETransformerBlock)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 - build and validate the cached MoE transformer

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

Stack blocks, tie token embeddings, validate every cache, and implement greedy cached generation. Full/chunk parity is required only with unbounded capacity.

<details><summary>Expected output</summary>

```text
unbounded full and tokenwise cached logits agree
finite-capacity full pass keeps 4 assignments; token chunks keep 6
greedy cache output matches full-prefix argmax
malformed caches raise ValueError
```

</details>

<details><summary>Help</summary>

All layer caches must be simultaneously empty or populated, have matching `(batch, heads, time, head_dim)` shapes, and share past length. Use `capacity_factor=inf` in greedy
generation.

</details>

<details><summary>Interpretation</summary>

A finite-capacity router allocates slots within each forward call. Changing chunk boundaries changes the competition set and can change kept assignments, so finite-capacity cache
parity is not a valid invariant.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** With unbounded capacity, will cached greedy decoding give exactly the same logits as one full forward pass?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class SparseMoETransformer(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         raise NotImplementedError()

#     def forward(self, input_ids, *, caches=None, use_cache=False, capacity_factor=None, force_expert=None, ablate_experts=(), moe_token_mask=None):
#         raise NotImplementedError()

#     def greedy_generate(self, input_ids, max_new_tokens):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class SparseMoETransformer(nn.Module):
    """A complete decoder-only transformer whose FFNs are sparse MoE layers."""

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding.from_pretrained(
            sinusoidal_position_table(config.max_seq_len, config.d_model), freeze=True
        )
        self.blocks = nn.ModuleList([MoETransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        caches: Sequence[tuple[t.Tensor, t.Tensor] | None] | None = None,
        use_cache: bool = False,
        capacity_factor: float | None = None,
        force_expert: int | None = None,
        ablate_experts: Iterable[int] = (),
        moe_token_mask: t.Tensor | None = None,
    ) -> ModelOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        batch, sequence = input_ids.shape
        if sequence == 0:
            raise ValueError("input_ids must contain at least one token.")
        if caches is None:
            caches = [None] * len(self.blocks)
        if len(caches) != len(self.blocks):
            raise ValueError("One cache entry is required per transformer block.")
        if any(cache is None for cache in caches) and not all(cache is None for cache in caches):
            raise ValueError("Caches must be either empty for every layer or populated for every layer.")
        past_lengths: list[int] = []
        for cache in caches:
            if cache is None:
                past_lengths.append(0)
                continue
            if not isinstance(cache, (tuple, list)) or len(cache) != 2:
                raise ValueError("Each layer cache must be a (key, value) pair.")
            key, value = cache
            expected_prefix = (batch, self.config.n_heads)
            if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
                raise ValueError("Cached keys and values must share shape (batch, heads, time, head_dim).")
            if key.shape[:2] != expected_prefix or key.shape[-1] != self.config.d_model // self.config.n_heads:
                raise ValueError("Cache batch, head, or head-dimension does not match the model input.")
            if key.device != input_ids.device or value.device != input_ids.device:
                raise ValueError("Caches and input_ids must be on the same device.")
            past_lengths.append(key.shape[-2])
        if len(set(past_lengths)) != 1:
            raise ValueError("Every layer cache must contain the same number of past tokens.")
        past_length = past_lengths[0]
        positions = past_length + t.arange(sequence, device=input_ids.device)
        if int(positions[-1]) >= self.config.max_seq_len:
            raise ValueError("Sequence exceeds max_seq_len.")
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)[None]
        new_caches, moe_outputs = [], []
        token_mask = (
            t.ones((batch, sequence), dtype=t.bool, device=input_ids.device)
            if moe_token_mask is None
            else moe_token_mask.to(device=input_ids.device, dtype=t.bool)
        )
        if token_mask.shape != input_ids.shape:
            raise ValueError("moe_token_mask must have the same shape as input_ids.")
        for block, cache in zip(self.blocks, caches, strict=True):
            hidden, new_cache, moe_output = block(
                hidden,
                past_kv=cache,
                token_mask=token_mask,
                capacity_factor=capacity_factor,
                force_expert=force_expert,
                ablate_experts=ablate_experts,
            )
            new_caches.append(new_cache)
            moe_outputs.append(moe_output)
        logits = self.lm_head(self.final_norm(hidden))
        return ModelOutput(logits, tuple(new_caches) if use_cache else None, tuple(moe_outputs))

    @t.inference_mode()
    def greedy_generate(self, input_ids: t.Tensor, max_new_tokens: int) -> t.Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative.")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape (batch, nonzero sequence).")
        if input_ids.shape[1] + max_new_tokens > self.config.max_seq_len:
            raise ValueError("Requested generation exceeds max_seq_len.")
        generated = input_ids
        caches = None
        next_input = input_ids
        for _ in range(max_new_tokens):
            output = self(next_input, caches=caches, use_cache=True, capacity_factor=math.inf)
            next_input = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated = t.cat([generated, next_input], dim=1)
            caches = output.caches
        return generated
# END SOLUTION

# HIDE
if MAIN:
    tests.test_causal_attention_has_no_future_leakage(CausalSelfAttention)
# END HIDE
# HIDE
if MAIN:
    tests.test_complete_model_and_cache_parity(SparseMoETransformer)
# END HIDE
# HIDE
if MAIN:
    tests.test_finite_capacity_resets_per_chunk_and_unbounded_greedy_is_exact(SparseMoETransformer)
# END HIDE
# HIDE
if MAIN:
    tests.test_finite_capacity_decoder_has_prefix_and_batch_invariance(SparseMoETransformer)
# END HIDE
# HIDE
if MAIN:
    tests.test_malformed_caches_are_rejected(SparseMoETransformer)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 - construct the mixed-operation language task

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 22 minutes on this exercise.
> ```

Generate `BOS, value, operation, next_value, ...` streams where operations can change at every transition. Grade only predictions after operation tokens.

<details><summary>Expected output</summary>

```text
copy/successor/predecessor exact examples match
perfect operation-position logits give loss < 1e-6
```

</details>

<details><summary>Help</summary>

For a mixed row, `regimes` has shape `(batch, n_data_tokens - 1)`. Interleave each operation immediately before the value it determines.

</details>

<details><summary>Interpretation</summary>

Every target has exact ground truth. The fixed-position objective grades the same routed positions for every row while allowing operation identities to be genuinely mixed.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def regime_transition(regime, value, modulus=5):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def regime_transition(regime: t.Tensor, value: t.Tensor, modulus: int = 5) -> t.Tensor:
    """Three exact transition rules used by the controlled language task."""

    return t.where(
        regime.eq(0),
        value,
        t.where(regime.eq(1), value + 1, value - 1),
    ).remainder(modulus)
# END SOLUTION


# EXERCISE
# def make_regime_sequences(regimes, starts, n_data_tokens, modulus=5):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def make_regime_sequences(
    regimes: t.Tensor,
    starts: t.Tensor,
    n_data_tokens: int,
    modulus: int = 5,
) -> t.Tensor:
    """Create ``BOS, x0, REGIME, x1, REGIME, ...`` instruction streams.

    The prediction after each regime token is the transition result. Repeating
    the operation token makes the expert decision observable at the position
    where its output is graded, rather than letting routing correlate with the
    numeric value tokens by accident.
    """

    if starts.ndim != 1 or regimes.shape[0] != starts.shape[0] or regimes.ndim not in (1, 2):
        raise ValueError("regimes must be (batch,) or (batch, transitions), matching starts.")
    if bool(((regimes < 0) | (regimes >= len(REGIME_NAMES))).any()):
        raise ValueError("regimes must be in {0, 1, 2}.")
    if regimes.ndim == 1:
        operations = regimes[:, None].expand(-1, n_data_tokens - 1)
    else:
        if regimes.shape[1] != n_data_tokens - 1:
            raise ValueError("A mixed regime stream needs one operation per transition.")
        operations = regimes
    values = [starts.remainder(modulus)]
    for position in range(n_data_tokens - 1):
        values.append(regime_transition(operations[:, position], values[-1], modulus))
    data = t.stack(values, dim=1) + DATA_TOKEN_OFFSET
    sequence = t.empty(
        starts.numel(),
        2 * n_data_tokens,
        dtype=t.long,
        device=regimes.device,
    )
    sequence[:, 0] = BOS_TOKEN
    sequence[:, 1] = data[:, 0]
    if n_data_tokens > 1:
        sequence[:, 2::2] = operations + REGIME_TOKEN_OFFSET
        sequence[:, 3::2] = data[:, 1:]
    return sequence
# END SOLUTION


# EXERCISE
# def next_token_loss(logits, sequences):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def next_token_loss(logits: t.Tensor, sequences: t.Tensor) -> t.Tensor:
    """Cross entropy on data-token targets; the regime-token target is excluded."""

    if logits.shape[:2] != (sequences.shape[0], sequences.shape[1] - 1):
        raise ValueError("logits must correspond to sequences[:, :-1].")
    targets = sequences[:, 1:]
    input_tokens = sequences[:, :-1]
    mask = input_tokens[0].ge(REGIME_TOKEN_OFFSET) & input_tokens[0].lt(DATA_TOKEN_OFFSET)
    if not t.equal(
        input_tokens.ge(REGIME_TOKEN_OFFSET) & input_tokens.lt(DATA_TOKEN_OFFSET),
        mask[None].expand_as(input_tokens),
    ):
        raise ValueError("All rows must share regime-token positions for batched grading.")
    return F.cross_entropy(logits[:, mask].reshape(-1, logits.shape[-1]), targets[:, mask].reshape(-1))
# END SOLUTION

# HIDE
if MAIN:
    tests.test_regime_dataset_is_exact_and_causal(make_regime_sequences)
# END HIDE
# HIDE
if MAIN:
    tests.test_next_token_objective_grades_only_operations(next_token_loss)
# END HIDE
# HIDE
if MAIN:
    tests.test_chance_baselines_match_evaluator_support()
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 - fit a current-token-delexicalized router probe

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Build one row per operation event, preserve its causal prefix, replace the current operation token with `BOS_TOKEN`, and extract the router probabilities at that position. Then fit
a closed-form ridge probe with a bias column on dev and evaluate on disjoint final data.

<details><summary>Expected output</summary>

```text
matched prefixes with copy/successor/predecessor labels have identical delexicalized features
one-hot features recover all labels in the probe-mechanics test
signature context-only accuracy is near 1/3, not the leaked current-token score
```

</details>

<details><summary>Help</summary>

Use `nonzero(operation_mask, as_tuple=True)` to gather event rows and positions. Clone each source row, replace only its current operation token, and rely on causal attention to
exclude future tokens. Solve the ridge normal equation with `torch.linalg.solve`.

</details>

<details><summary>Interpretation</summary>

The operation token is a legitimate input to the model but an invalid feature for a probe whose target is that token's identity. This probe asks only whether the preceding context
predicts the independently assigned current operation. Direct routes by operation are reported separately as descriptive behavior.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Three prefixes differ only at the current operation token. Will their delexicalized router features be identical?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def delexicalized_router_event_features(model, sequences):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def delexicalized_router_event_features(
    model: SparseMoETransformer,
    sequences: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Return router features after hiding the current operation token.

    Each operation event becomes one evaluation row. Its exact causal prefix is
    retained, but the current operation token is replaced by ``BOS_TOKEN``.
    Future tokens cannot affect the selected router state because attention is
    causal. The resulting probe therefore measures context-only decodability,
    not the trivial identity of the token presented to the router.
    """

    inputs = sequences[:, :-1]
    operation_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    row_ids, positions = t.nonzero(operation_mask, as_tuple=True)
    if row_ids.numel() == 0:
        raise ValueError("sequences must contain at least one operation event.")
    event_inputs = inputs[row_ids].clone()
    event_masks = operation_mask[row_ids]
    event_ids = t.arange(row_ids.numel(), device=inputs.device)
    labels = event_inputs[event_ids, positions] - REGIME_TOKEN_OFFSET
    event_inputs[event_ids, positions] = BOS_TOKEN
    route = model(
        event_inputs,
        capacity_factor=math.inf,
        moe_token_mask=event_masks,
    ).moe_outputs[-1].router
    return route.probabilities[event_ids, positions], labels
# END SOLUTION


# EXERCISE
# def fit_router_probe(features, labels, n_classes=3, ridge=1e-3):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def fit_router_probe(features: t.Tensor, labels: t.Tensor, n_classes: int = 3, ridge: float = 1e-3) -> t.Tensor:
    """Closed-form ridge probe with an explicit bias column."""

    design = t.cat([features, t.ones(features.shape[0], 1, device=features.device)], dim=1)
    targets = F.one_hot(labels, num_classes=n_classes).float()
    identity = t.eye(design.shape[1], device=design.device, dtype=design.dtype)
    return t.linalg.solve(design.T @ design + ridge * identity, design.T @ targets)
# END SOLUTION


# EXERCISE
# def predict_router_probe(features, weights):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def predict_router_probe(features: t.Tensor, weights: t.Tensor) -> t.Tensor:
    design = t.cat([features, t.ones(features.shape[0], 1, device=features.device)], dim=1)
    return (design @ weights).argmax(dim=-1)
# END SOLUTION

# HIDE
if MAIN:
    tests.test_router_probe_recovers_known_histograms(fit_router_probe, predict_router_probe)
# END HIDE
# HIDE
if MAIN:
    tests.test_delexicalized_router_probe_hides_current_operation_token(delexicalized_router_event_features)
# END HIDE

# HIDE
if MAIN:
    delex_demo_operations = t.tensor([
        [0, 1, 2, 0],
        [1, 1, 2, 0],
        [2, 1, 2, 0],
    ])
# END HIDE
# HIDE
if MAIN:
    delex_demo_sequences = make_regime_sequences(
        delex_demo_operations,
        t.tensor([2, 2, 2]),
        n_data_tokens=5,
    )
# END HIDE
# HIDE
if MAIN:
    delex_demo_model = SparseMoETransformer(
        MoEConfig(d_model=12, n_heads=3, d_expert=18, max_seq_len=20)
    ).eval()
# END HIDE
# HIDE
if MAIN:
    delex_demo_features, delex_demo_labels = delexicalized_router_event_features(
        delex_demo_model,
        delex_demo_sequences,
    )
# END HIDE
# HIDE
if MAIN:
    delex_first_events = t.arange(3) * delex_demo_operations.shape[1]
# END HIDE
# HIDE
if MAIN:
    print("first-event labels:", delex_demo_labels[delex_first_events].tolist())
# END HIDE
# HIDE
if MAIN:
    print("matched-prefix delexicalized features:\n", delex_demo_features[delex_first_events])
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 11 - test expert-label symmetry

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.
> ```

Deep-copy an MoE and apply the same permutation to router output rows and expert modules.

<details><summary>Expected output</summary>

```text
coherently permuted and original outputs agree to floating precision
```

</details>

<details><summary>Help</summary>

If new expert `j` is old expert `permutation[j]`, new router row `j` must be the same old row.

</details>

<details><summary>Interpretation</summary>

Expert numbers have no intrinsic meaning. The signature heatmap is one seed with arbitrary expert labels, not a canonical cross-seed alignment.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def permute_moe_experts(moe: SparseMoE, permutation: Sequence[int]) -> SparseMoE:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def permute_moe_experts(moe: SparseMoE, permutation: Sequence[int]) -> SparseMoE:
    """Relabel router outputs and experts together, preserving the represented function."""

    permutation = tuple(permutation)
    if sorted(permutation) != list(range(moe.config.n_experts)):
        raise ValueError("permutation must contain every expert exactly once.")
    result = copy.deepcopy(moe)
    with t.no_grad():
        result.router.weight.copy_(moe.router.weight[list(permutation)])
        result.router.bias.copy_(moe.router.bias[list(permutation)])
    result.expert_mlps.experts = nn.ModuleList(
        [copy.deepcopy(moe.expert_mlps.experts[index]) for index in permutation]
    )
    return result
# END SOLUTION

# HIDE
if MAIN:
    tests.test_coherent_expert_permutation_is_invariant(permute_moe_experts)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 12 - run exhaustive fixed-model interventions

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

For one trained model and one fixed final stream, score every operation after ablating each expert and after forcing each expert. Preferred experts are selected separately from dev
routing; the final stream is used only for effect estimation.

<details><summary>Expected output</summary>

```text
intact `(3,)`, ablated `(3, 3)`, forced `(3, 3)`
all nine ablations and all nine forcing cells match direct evaluations
```

</details>

<details><summary>Help</summary>

Compute the intact vector once, then stack one evaluation per expert along the expert axis. There are no random intervention “seeds”: the three trained model seeds are the
independent repetitions, while each fixed model uses the exhaustive table.

</details>

<details><summary>Interpretation</summary>

These interventions test functional dependence within each independently trained toy model; a near-zero ablation effect is a failed importance claim, even when forcing an expert
causes damage. Expert numbers remain permutation-symmetric, and preferred-expert selection is protected from final-test reuse.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** If you ablate the expert that gets 89% of the 'copy' tokens, how much accuracy will 'copy' lose?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def next_token_accuracy_by_regime(logits, sequences):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def next_token_accuracy_by_regime(logits: t.Tensor, sequences: t.Tensor) -> t.Tensor:
    """Accuracy for each operation, even when every sequence mixes operations."""

    targets = sequences[:, 1:]
    inputs = sequences[:, :-1]
    predictions = logits.argmax(dim=-1)
    labels = inputs - REGIME_TOKEN_OFFSET
    values = []
    for regime in range(len(REGIME_NAMES)):
        mask = labels.eq(regime)
        if not bool(mask.any()):
            raise ValueError(f"No {REGIME_NAMES[regime]} events are present in this evaluation stream.")
        values.append(predictions[mask].eq(targets[mask]).float().mean())
    return t.stack(values)
# END SOLUTION


# EXERCISE
# @t.inference_mode()
# def evaluate_sparse_by_regime(model, sequences, *, force_expert=None, ablate_experts=()):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def evaluate_sparse_by_regime(
    model: SparseMoETransformer,
    sequences: t.Tensor,
    *,
    force_expert: int | None = None,
    ablate_experts: Iterable[int] = (),
) -> t.Tensor:
    inputs = sequences[:, :-1]
    moe_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    output = model(
        inputs,
        capacity_factor=math.inf,
        force_expert=force_expert,
        ablate_experts=ablate_experts,
        moe_token_mask=moe_mask,
    )
    return next_token_accuracy_by_regime(output.logits, sequences)
# END SOLUTION


# EXERCISE
# @t.inference_mode()
# def causal_expert_intervention_table(model, sequences):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def causal_expert_intervention_table(
    model: SparseMoETransformer,
    sequences: t.Tensor,
) -> CausalInterventionResult:
    """Exhaustively ablate and force every expert on a fixed trained model.

    These effects establish dependence only for this trained toy model and
    evaluation stream. They do not identify a universal expert concept.
    """

    intact = evaluate_sparse_by_regime(model, sequences)
    ablated = t.stack(
        [evaluate_sparse_by_regime(model, sequences, ablate_experts=(expert,)) for expert in range(model.config.n_experts)],
        dim=1,
    )
    forced = t.stack(
        [evaluate_sparse_by_regime(model, sequences, force_expert=expert) for expert in range(model.config.n_experts)],
        dim=1,
    )
    return CausalInterventionResult(intact, ablated, forced)
# END SOLUTION

# HIDE
if MAIN:
    tests.test_causal_intervention_table_matches_direct_runs(causal_expert_intervention_table)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

Compose blocks, cache validation and greedy generation, keeping finite-capacity boundaries explicit. Build exact mixed streams, hide current operation tokens from probes and test
expert permutation/interventions.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Test the specialization hypothesis
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The experiment's plumbing

The experiment needs a few pieces that are not the point of the lesson: unique mixed train, dev and final streams (the longer evaluation samples unique 17-data-token rows), an
equal-width dense baseline, accuracy and entropy helpers, compute accounting and the plotting code. They live in `utils.py`. This page keeps what you need to read: the training loop.

One thing to know about the accounting. The dense block gathers only graded operation positions before its FFN, while sparse experts execute their padded `(experts, capacity)` buffer.
Rounding each sequence's capacity up pads the default sparse buffer to 1,620 slots against 1,440 dense slots, so equal width is not equal executed work. The router linear layer also
evaluates **all input positions**, including those excluded from expert capacity, and its FLOPs are counted from the full router-logit tensor.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_disjoint_streams_are_unique_and_genuinely_mixed()
if MAIN:
    tests.test_factorial_models_clone_identical_sparse_initialization_and_align_dense()
if MAIN:
    tests.test_measured_ffn_accounting_matches_slots_and_keeps_router_overhead_separate()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The training loop

For each seed, one sparse initialization is deep-copied into the four aux/z conditions and its shared weights are copied into the dense baseline, so all five conditions see
identical ordered batches. Locate the task loss, aux loss, z-loss, `zero_grad`, `backward` and optimizer step before moving on.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_sparse_model(
    model: SparseMoETransformer,
    config: TrainingConfig,
    *,
    aux_coefficient: float,
    z_coefficient: float,
    device: t.device,
    train_batches: t.Tensor | None = None,
    dev_sequences: t.Tensor | None = None,
) -> TrainingTrace:
    model.to(device).train()
    optimizer = t.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if train_batches is None or dev_sequences is None:
        streams = build_disjoint_mixed_streams(config, seed=config.seed, device=device)
        train_batches = streams.train_batches
        dev_sequences = streams.dev_sequences
    if train_batches.shape[:2] != (config.steps, config.batch_size):
        raise ValueError("train_batches must have shape (steps, batch_size, sequence).")
    trace_steps, losses, accuracies, soft_entropies, hard_entropies, dropped, log_partition_rms = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for step in range(1, config.steps + 1):
        sequences = train_batches[step - 1]
        inputs = sequences[:, :-1]
        moe_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
        output = model(
            inputs,
            capacity_factor=model.config.capacity_factor,
            moe_token_mask=moe_mask,
        )
        language_loss = next_token_loss(output.logits, sequences)
        aux = t.stack([item.load_balancing_loss for item in output.moe_outputs]).mean()
        z_loss = t.stack([item.router_z_loss for item in output.moe_outputs]).mean()
        loss = language_loss + aux_coefficient * aux + z_coefficient * z_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % config.eval_every == 0 or step == config.steps:
            model.eval()
            with t.no_grad():
                eval_inputs = dev_sequences[:, :-1]
                eval_mask = eval_inputs.ge(REGIME_TOKEN_OFFSET) & eval_inputs.lt(DATA_TOKEN_OFFSET)
                eval_output = model(
                    eval_inputs,
                    capacity_factor=model.config.capacity_factor,
                    moe_token_mask=eval_mask,
                )
            trace_steps.append(step)
            losses.append(float(language_loss.detach().item()))
            accuracies.append(next_token_accuracy(eval_output.logits, dev_sequences))
            soft_entropies.append(
                normalized_router_entropy(eval_output.moe_outputs[-1].router.probabilities, eval_mask)
            )
            hard_entropies.append(
                normalized_load_entropy(eval_output.moe_outputs[-1].capacity.requested_counts)
            )
            dropped.append(eval_output.moe_outputs[-1].capacity.dropped_fraction)
            log_partition_rms.append(
                router_log_partition_rms(eval_output.moe_outputs[-1].router.logits, eval_mask)
            )
            model.train()
    model.eval()
    return TrainingTrace(
        tuple(trace_steps),
        tuple(losses),
        tuple(accuracies),
        tuple(soft_entropies),
        tuple(hard_entropies),
        tuple(dropped),
        tuple(log_partition_rms),
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature Result: task accuracy cannot certify routing health

Run the complete CPU experiment from the definitions above. This is live training over three independent seeds, not a fixture or serialized report. The output prints routing,
capacity ledgers, factorial effects, and exhaustive intervention tables before rendering the six-panel result.

Before running, write down two distinct hypotheses: (1) load-balancing loss
changes routing health; (2) the dev-preferred expert is more necessary than
other experts. Keep the original positive-specialization decision rule below.
A failed rule is a result to explain, not a reason to change its threshold.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** The balanced model (aux+z) and the collapsed one (neither) both train for 180 steps. How different will their final accuracies be?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    figure_path = root_dir / chapter / "exercises" / "part2_mixture_of_experts" / "media" / "mixture_of_experts_signature.png"
if MAIN:
    signature_started = time.perf_counter()
if MAIN:
    signature = run_cpu_experiment(steps=180, seeds=(7, 19, 31), save_path=figure_path)
if MAIN:
    signature_seconds = time.perf_counter() - signature_started

if MAIN:
    headline_keys = (
        "aux_z_final_test_accuracy",
        "neither_final_test_accuracy",
        "aux_z_hard_load_entropy",
        "neither_hard_load_entropy",
        "neither_dropped_fraction",
        "context_only_router_probe_accuracy",
        "context_only_shuffled_label_probe_accuracy",
        "factorial_aux_main_effect_hard_load_entropy",
        "factorial_aux_main_effect_dropped_fraction",
        "factorial_z_main_effect_router_log_partition_rms",
        "preferred_expert_ablation_drop",
        "mean_nonpreferred_expert_ablation_drop",
        "preferred_expert_forcing_drop",
        "mean_nonpreferred_expert_forcing_drop",
        "router_evaluated_positions",
        "sparse_router_matmul_flops",
    )
if MAIN:
    for name in headline_keys:
        print(f"{name:55s} mean={signature.metrics[name]:.6f} seeds={signature.seed_metrics[name]}")
if MAIN:
    print(f"CPU wall time: {signature_seconds:.3f}s")
if MAIN:
    print("dev routing by operation:\n", signature.dev_routing_by_regime)
if MAIN:
    print("dev-selected preferred experts:", signature.preferred_experts.tolist())
if MAIN:
    print("final routing by operation:\n", signature.routing_by_regime)
if MAIN:
    print("requested / kept counts:", signature.requested_counts.tolist(), signature.kept_counts.tolist())
if MAIN:
    print("intact accuracy:", signature.intervention.intact_accuracy.tolist())
if MAIN:
    print("all-expert ablated accuracy:\n", signature.intervention.ablated_accuracy)
if MAIN:
    print("all-expert forced accuracy:\n", signature.intervention.forced_accuracy)
if MAIN:
    display(Image(filename=str(figure_path)))

if MAIN:
    assert signature.metrics["aux_z_final_test_accuracy"] >= 0.98
if MAIN:
    assert signature.metrics["dense_equal_width_final_test_accuracy"] >= 0.98
if MAIN:
    assert signature.metrics["aux_z_long_mixed_accuracy"] >= 0.60
if MAIN:
    assert signature.metrics["aux_z_hard_load_entropy"] >= 0.95
if MAIN:
    assert signature.metrics["neither_hard_load_entropy"] <= 0.05
if MAIN:
    assert signature.metrics["neither_dropped_fraction"] >= 0.60
if MAIN:
    assert signature.metrics["context_only_router_probe_accuracy"] <= ROUTER_PROBE_CHANCE_ACCURACY + 0.12
if MAIN:
    assert signature.metrics["context_only_shuffled_label_probe_accuracy"] <= ROUTER_PROBE_CHANCE_ACCURACY + 0.12
if MAIN:
    assert signature.metrics["factorial_aux_main_effect_hard_load_entropy"] > 0.20
if MAIN:
    assert signature.metrics["factorial_aux_main_effect_dropped_fraction"] < -0.20
if MAIN:
    assert signature.metrics["factorial_z_main_effect_router_log_partition_rms"] < 0
if MAIN:
    specialization_supported = signature.metrics["preferred_expert_ablation_drop"] > signature.metrics["mean_nonpreferred_expert_ablation_drop"]
if MAIN:
    print("Preferred-expert ablation hypothesis:", "SUPPORTED" if specialization_supported else "REJECTED")
if MAIN:
    assert signature.metrics["mean_nonpreferred_expert_forcing_drop"] > signature.metrics["preferred_expert_forcing_drop"]
if MAIN:
    assert signature.metrics["coherent_expert_permutation_max_diff"] <= 3e-6
if MAIN:
    assert signature.metrics["sparse_executed_ffn_slots"] == 1620, "Account for per-sequence capacity rounding."
if MAIN:
    assert signature.metrics["sparse_ffn_matmul_flops"] / signature.metrics["dense_ffn_matmul_flops"] == 1.125, "Padded sparse work exceeds this equal-width dense control."
if MAIN:
    assert signature.metrics["router_evaluated_positions"] > signature.metrics["active_operation_tokens"]
if MAIN:
    print("Mechanics and regularizer checks passed; inspect the specialization verdict above.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/mixture_of_experts_signature.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Interpreting the Result

- **Panel A:** all models are scored over the evaluator's full 15-logit prediction support, so uniform chance is `1/15`. The five data tokens are the only targets, but the evaluator does not suppress the other ten logits.
- **Panel B:** final hard routes are descriptive because the operation token legitimately enters the model. Stars use preferred experts selected on disjoint dev data. The separately reported delexicalized context probe stays near its three-class `1/3` chance.
- **Panel C:** each dot is one independently initialized/trained seed. Positive aux effects on hard-load entropy and negative aux effects on drop fraction directly test load balancing; a negative z effect on log-partition RMS directly tests scale control.
- **Panel D:** the first seed's fixed model is evaluated in every expert-by-operation ablation cell. No resampled choices are treated as repetitions.
- **Panel E:** sparse FFNs execute 12.5% more padded slots than the dense control on this stream. Router FLOPs use every routed input position, not only operation positions admitted to experts.
- **Panel F:** raw log-partition RMS by condition makes the z-loss scale effect visible alongside the paired contrast.

Ablating the dev-preferred expert costs 1.4 points of accuracy on average (0.027, 0.001 and 0.013 over the seeds), against 0.4 points for a non-preferred expert. The printed verdict is
SUPPORTED, because the preferred drop is larger, but the effect is tiny: this model is not visibly *depending* on the expert it prefers. Forcing is a different intervention. Forcing a
non-preferred expert is disruptive (a 29-point drop), and that damage does not show that a normally used expert is necessary. Preserved argmax accuracy does not prove zero logit effect
either. The long-stream accuracy near 0.66 is another visible limitation.

Is "no visible drop" a finding about these experts, or about the measurement? The planted control below settles it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A control that must show an effect: planted specialists

Ablation found almost nothing in the trained models. Before reading that as "the experts are not specialised", check that this measurement *can* find something. We'll build a
model where we know the answer. A router you set by hand sends each operation to its own expert, and each expert only ever sees, and is only trained on, its own operation. If
ablation works, removing an expert must wipe out exactly its operation.

One more ingredient is needed. In this toy task attention alone can carry the previous value to the answer, so even a specialised expert could be skipped. `restrict_planted_shortcuts`
(in `utils.py`) closes that road: attention may only write into dimensions the unembedding cannot read, so the expert is the only route from "the value" to "the answer".
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - plant a router that sends each operation to its own expert

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `plant_operation_router(model)`. The router is a linear layer reading the (layer-normed) residual stream, so give each operation token a private direction in the embedding and
make one router row read it:

- operation token `REGIME_TOKEN_OFFSET + k` gets an embedding that is zero everywhere except `PLANTED_OPERATION_DIMS[k]`, where it is `5.0`;
- router row `k` is zero except for weight `10.0` on that same dimension, and every router bias is zero.

Return the model. Copy goes to expert 0, successor to expert 1, predecessor to expert 2.

<details><summary>Hint</summary>

Do it under `t.no_grad()`. `model.blocks[0].moe.router` is an `nn.Linear(d_model, n_experts)`, so row `k` of `router.weight` is expert `k`'s read-out vector.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def plant_operation_router(model):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def plant_operation_router(model: SparseMoETransformer) -> SparseMoETransformer:
    """Hand-set the embeddings of the operation tokens and a router that reads them."""

    router = model.blocks[0].moe.router
    with t.no_grad():
        router.weight.zero_()
        router.bias.zero_()
        for operation, dim in enumerate(PLANTED_OPERATION_DIMS):
            token = REGIME_TOKEN_OFFSET + operation
            model.token_embedding.weight[token] = 0
            model.token_embedding.weight[token, dim] = 5.0
            router.weight[operation, dim] = 10.0
    return model
# END SOLUTION

# HIDE
if MAIN:
    tests.test_plant_operation_router_sends_each_operation_to_its_own_expert(plant_operation_router)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

If the test says an operation went to the wrong expert, check that the embedding dimension you write and the router column you read are the same entry of `PLANTED_OPERATION_DIMS`.

</details>

<details><summary>Solution</summary>

```python
SOLUTION
```
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now train the planted model. The function below builds a fresh model, plants the router, closes the shortcuts, and trains with no load-balancing or z-loss (the router is frozen, so
they would do nothing). Because the router is fixed, expert `k` only ever receives, and is only ever trained on, operation `k`. The `router_ignores_operation` flag builds the
deliberately wrong version, a router that sends every token to expert 0, which the test below must reject.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def planted_specialist_model(
    seed: int = 0,
    steps: int = 150,
    router_ignores_operation: bool = False,
) -> tuple[SparseMoETransformer, MixedSequenceStreams]:
    """Train experts on a hand-set router, and return the model with its data streams."""

    t.manual_seed(seed)
    model = plant_operation_router(SparseMoETransformer(MoEConfig(capacity_factor=math.inf, router_bias_init=0.0)))
    if router_ignores_operation:
        with t.no_grad():  # the wrong control: expert 0 for everything
            model.blocks[0].moe.router.weight.zero_()
            model.blocks[0].moe.router.bias.copy_(t.tensor([20.0, 0.0, 0.0]))
    restrict_planted_shortcuts(model)
    training = TrainingConfig(steps=steps, seed=seed)
    streams = build_disjoint_mixed_streams(training, seed=seed, device=device)
    train_sparse_model(
        model,
        training,
        aux_coefficient=0.0,
        z_coefficient=0.0,
        device=device,
        train_batches=streams.train_batches,
        dev_sequences=streams.dev_sequences,
    )
    return model, streams

# HIDE
if MAIN:
    tests.test_planted_specialists_lose_exactly_their_operation_when_ablated(planted_specialist_model)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now put the planted control on the same axes as the trained conditions: accuracy and hard-load entropy for the four aux/z conditions over three seeds, with the expert-ablation drop beneath.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    planted_measures = [measure_model(*planted_specialist_model(seed=seed)) for seed in (7, 19, 31)]
if MAIN:
    for name in ("accuracy", "load_entropy", "ablation_drop"):
        print(f"planted {name:14s}", [round(row[name], 3) for row in planted_measures])
if MAIN:
    hides_routing_path = root_dir / chapter / "exercises" / "part2_mixture_of_experts" / "media" / "accuracy_hides_routing.png"
if MAIN:
    hides_routing_figure = render_accuracy_hides_routing(signature, planted_measures, hides_routing_path)
if MAIN:
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/accuracy_hides_routing.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

- **Panel A** is the paradox: all five columns sit at 0.95 to 1.0, far above chance (1/15). Accuracy can't tell them apart.
- **Panel B** separates them. With a load-balancing loss (`aux+z`, `aux-only`) the three experts share the load (entropy near 1).
  With neither loss the router collapses onto one expert (entropy 0), and `z-only` lands in between and varies a lot from seed to seed. The planted router is balanced by construction.
- **Panel C** is the control. Ablating the preferred expert costs the trained models roughly nothing, balanced or collapsed (0.0 to 0.03 per seed).
  The planted specialists lose about 1.0: ablate the expert that owns an operation and that operation falls to or below chance. So the measurement *can* find a dependence when there is one.
- What the trained models show is therefore a real finding about them, not a blind spot of the measurement, but a narrow one.
  In this toy a trained attention layer can carry most of the answer without the expert, so a router can collapse and accuracy and ablation both stay flat. It does not say that experts in a large model are redundant.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try It Yourself

Change `play_aux`, `play_z`, or `play_capacity`, then inspect the training trace, requested/kept expert counts, dev and final route tables, and every final intervention. This
60-step run is exploratory.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** If you raise `play_capacity` from 0.75 to 1.0, does the dropped fraction fall to zero?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    play_seed = 43
if MAIN:
    play_aux = 0.2
if MAIN:
    play_z = 0.0
if MAIN:
    play_capacity = 0.75
if MAIN:
    play_training = TrainingConfig(steps=60, batch_size=63, train_data_tokens=9, eval_every=20, seed=play_seed)
if MAIN:
    play_streams = build_disjoint_mixed_streams(play_training, seed=play_seed, device=device)
if MAIN:
    play_models, _ = clone_factorial_models(MoEConfig(capacity_factor=play_capacity), seed=play_seed)
if MAIN:
    play_model = play_models["aux-only"]
if MAIN:
    play_trace = train_sparse_model(
        play_model,
        play_training,
        aux_coefficient=play_aux,
        z_coefficient=play_z,
        device=device,
        train_batches=play_streams.train_batches,
        dev_sequences=play_streams.dev_sequences,
    )
if MAIN:
    play_accuracy, play_moe = evaluate_sparse(
        play_model,
        play_streams.final_test_sequences,
        capacity_factor=play_capacity,
    )
if MAIN:
    play_inputs = play_streams.final_test_sequences[:, :-1]
if MAIN:
    play_mask = play_inputs.ge(REGIME_TOKEN_OFFSET) & play_inputs.lt(DATA_TOKEN_OFFSET)
if MAIN:
    play_dev_routing = routing_by_regime(play_model, play_streams.dev_sequences)
if MAIN:
    play_final_routing = routing_by_regime(play_model, play_streams.final_test_sequences)
if MAIN:
    play_preferred = play_dev_routing.argmax(dim=-1)
if MAIN:
    play_intervention = causal_expert_intervention_table(play_model, play_streams.final_test_sequences)
if MAIN:
    print("trace steps:", play_trace.steps)
if MAIN:
    print("trace hard-load entropy:", play_trace.hard_load_entropies)
if MAIN:
    print("trace drop fraction:", play_trace.dropped_fractions)
if MAIN:
    print("trace log-partition RMS:", play_trace.router_log_partition_rms)
if MAIN:
    print({
        "final_test_accuracy": play_accuracy,
        "soft_probability_entropy": normalized_router_entropy(play_moe.router.probabilities, play_mask),
        "hard_load_entropy": normalized_load_entropy(play_moe.capacity.requested_counts),
        "dropped_fraction": play_moe.capacity.dropped_fraction,
        "requested_counts": play_moe.capacity.requested_counts.tolist(),
        "kept_counts": play_moe.capacity.kept_counts.tolist(),
    })
if MAIN:
    print("dev routing:\n", play_dev_routing)
if MAIN:
    print("dev-selected preferred experts:", play_preferred.tolist())
if MAIN:
    print("final routing:\n", play_final_routing)
if MAIN:
    print("all-expert ablated accuracy:\n", play_intervention.ablated_accuracy)
if MAIN:
    print("all-expert forced accuracy:\n", play_intervention.forced_accuracy)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

Accuracy was the same (about 0.99) whether routing was balanced or collapsed, and ablating the preferred expert cost almost nothing.
A planted-specialist control, with a hand-set router and experts trained on one operation each, shows the drop (about 1.0) that the trained models never do, so the measurement is able to find a dependence and the trained toy simply doesn't have a visible one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Look inside a real MoE
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The toy taught you what a router, capacity and an ablation are, on a model small enough to plant the answer in. Now we'll do the same measurements on a model nobody planted anything in:
[Granite-3.1 1B-A400M](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base), IBM's open MoE language model.
It has 24 decoder layers, each with 32 experts, and its router picks 8 of them for every token, so about 400M of its 1.3B parameters are used per token.

Its router is the same thing you built in Part 1: a linear map from the token's hidden state to 32 logits, the top 8 kept, and a softmax over those 8 as the gates. In the Hugging Face code it's a module of its own, `model.model.layers[i].block_sparse_moe.router`, whose forward returns three things:

- `router_logits`, shape `(tokens, 32)`, in float32;
- `top_k_weights`, shape `(tokens, 8)`, the gates;
- `top_k_index`, shape `(tokens, 8)`, the chosen experts.

The model downloads about 2.7 GB the first time. It runs in about 3 GB of GPU memory in bfloat16; on CPU it runs in float32 and the cells below take a few minutes instead of seconds.

We'll feed it three kinds of text, all templated so they're comparable within a kind: 48 short Python functions, 48 two-sentence stories, and 48 columns of two-digit sums.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from part2_mixture_of_experts.utils import (
    DOMAINS,
    encode_domains,
    expert_load_entropy,
    load_granite_moe,
    loss_by_domain,
    make_domain_texts,
    moe_block,
)

if MAIN:
    real_device = t.device("cuda" if t.cuda.is_available() else "cpu")
    granite, granite_tokenizer = load_granite_moe(real_device)
    GRANITE_LAYERS = len(granite.model.layers)
    GRANITE_EXPERTS = granite.config.num_local_experts
    GRANITE_TOP_K = granite.config.num_experts_per_tok
    domain_texts = make_domain_texts(n=48, seed=0)
    domain_batches = encode_domains(granite_tokenizer, domain_texts, real_device)
    print(f"{GRANITE_LAYERS} layers, {GRANITE_EXPERTS} experts, top-{GRANITE_TOP_K}, on {real_device}")
    print(domain_texts["arithmetic"][0])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - read the router's choices

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `router_choices(model, tokens, layer)`, which runs the model once on `tokens` (shape `(batch, seq)`) and returns the experts the router of `layer` picked for every token, shape `(batch, seq, top_k)`.

Register a forward hook on `moe_block(model, layer).router`, keep its third output, and remove the hook afterwards, even if the forward pass fails. The router flattens batch and sequence into one axis, so reshape at the end.

<details><summary>Help - my hook changes the model's output</summary>

A forward hook that returns anything other than `None` replaces the module's output. `captured.setdefault(...)` returns its value, so a lambda built on it silently swaps the router's output for a tensor. Write a small `def` that stores the tensor and returns nothing.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def router_choices(model, tokens: t.Tensor, layer: int) -> t.Tensor:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def router_choices(model, tokens: t.Tensor, layer: int) -> t.Tensor:
    """Top-k expert ids, shape (batch, seq, top_k), that the router of `layer` picks for every token."""
    captured = {}

    def hook(module, inputs, output):
        captured["index"] = output[2]

    handle = moe_block(model, layer).router.register_forward_hook(hook)
    try:
        model(tokens)
    finally:
        handle.remove()
    return captured["index"].reshape(tokens.shape[0], tokens.shape[1], -1)
# END SOLUTION


if MAIN:
    tests.test_router_choices(router_choices)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Does the router treat the three kinds of text differently?

The next cell counts how often each expert is chosen at layer 12, the middle of the network, separately for each kind of text, and summarises each histogram by its **load entropy**: the entropy of the usage distribution divided by $\log 32$.
A value of 1 means all 32 experts are used equally; lower means the router concentrates on fewer experts. It's the same quantity as `normalized_load_entropy` in Part 2, computed on real routes.

It also asks which experts are most enriched for digit tokens: how much more often than average a token routed to that expert is a digit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PROBE_LAYER = 12
    domain_choices = {
        d: router_choices(granite, enc.input_ids, PROBE_LAYER)[enc.attention_mask.bool()]
        for d, enc in domain_batches.items()
    }
    usage = t.stack([t.bincount(domain_choices[d].flatten(), minlength=GRANITE_EXPERTS).float() for d in DOMAINS])
    usage_share = (usage / usage.sum(-1, keepdim=True)).cpu()
    entropies = {d: expert_load_entropy(domain_choices[d], GRANITE_EXPERTS) for d in DOMAINS}
    print("load entropy at layer 12:", {d: round(v, 3) for d, v in entropies.items()})

    all_choices = t.cat([domain_choices[d] for d in DOMAINS])
    all_ids = t.cat([domain_batches[d].input_ids[domain_batches[d].attention_mask.bool()] for d in DOMAINS])
    is_digit = t.tensor(
        [granite_tokenizer.decode([i], clean_up_tokenization_spaces=False).strip().isdigit() for i in all_ids.tolist()], device=all_choices.device
    )
    digit_rate = is_digit.float().mean()
    enrichment = t.stack(
        [is_digit[(all_choices == e).any(-1)].float().mean() / digit_rate for e in range(GRANITE_EXPERTS)]
    ).cpu()
    most_used = int(usage.sum(0).argmax())
    print(f"{digit_rate:.0%} of tokens are digits; most digit-enriched experts:",
          [(int(e), round(float(enrichment[e]), 2)) for e in enrichment.argsort(descending=True)[:4]])
    print(f"most used expert overall: {most_used} ({float(usage.sum(0)[most_used] / usage.sum()):.1%} of slots)")

    fig, ax = plt.subplots(figsize=(11, 3))
    width = 0.27
    for k, d in enumerate(DOMAINS):
        ax.bar(np.arange(GRANITE_EXPERTS) + (k - 1) * width, usage_share[k], width,
               label=f"{d} (entropy {entropies[d]:.2f})")
    ax.axhline(1 / GRANITE_EXPERTS, color="gray", linestyle=":", label="even use (1/32)")
    ax.set(xlabel="expert", ylabel="share of routing slots", title="Expert usage at layer 12, by kind of text",
           xticks=range(GRANITE_EXPERTS))
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Each group of three bars is one expert; the bar heights are the share of that kind of text's routing slots it took.
Arithmetic has the lowest load entropy (0.82, against 0.90 for code and 0.93 for prose): its routes pile onto fewer experts, and some experts (the digit-enriched ones, with enrichment above 2) are clearly used more by sums than by stories.
So the router's choices do depend on the kind of text.

That's a fact about the *choices*, not about what the experts do. Part 4 showed that routes can differ while each expert is still replaceable. The next exercise asks the causal question.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - remove experts from the real model

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Write a context manager `ablate_experts(model, layer, experts)`. Inside the `with` block, the router of `layer` can't choose any expert in `experts`: every token picks its top 8 from the remaining experts instead, with the gates renormalised over those 8.
Leaving the block restores the model exactly.

This is the ablation of Part 4, done the way a router would do it. Zeroing an expert's gate after the choice would leave the token with only 7 experts; setting its logit to $-\infty$ before the top-k lets the router pick its next favourite.

Do it with a forward hook on the router that returns a replacement for `(router_logits, top_k_weights, top_k_index)`. The router's `top_k` attribute is the number of experts per token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from contextlib import contextmanager


# EXERCISE
# @contextmanager
# def ablate_experts(model, layer: int, experts):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@contextmanager
def ablate_experts(model, layer: int, experts):
    """Inside the block, the router of `layer` can't choose `experts`: their logits are -inf before top-k."""
    experts = [experts] if isinstance(experts, int) else list(experts)
    router = moe_block(model, layer).router

    def hook(module, inputs, output):
        logits = output[0].clone()
        logits[:, experts] = -float("inf")
        top_logits, top_index = logits.topk(module.top_k, dim=-1)
        weights = t.softmax(top_logits, dim=-1).type_as(output[1])
        return output[0], weights, top_index

    handle = router.register_forward_hook(hook)
    try:
        yield model
    finally:
        handle.remove()
# END SOLUTION


if MAIN:
    tests.test_ablate_experts(ablate_experts, router_choices)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** The most-used expert at layer 12 takes 8% of all routing slots, against about 3% for an average expert. If you remove it, how much will the loss on prose rise: under 0.02 nats, about 0.1, or more than 0.5? And will removing a random expert do less?

The next cell removes the most-used expert, then three random experts one at a time (the control), and reports the change in next-token loss for each kind of text.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    base_loss = loss_by_domain(granite, granite_tokenizer, domain_texts)
    print("intact loss (nats):", {d: round(v, 3) for d, v in base_loss.items()})

    def loss_change(layer, experts):
        with ablate_experts(granite, layer, experts):
            ablated = loss_by_domain(granite, granite_tokenizer, domain_texts)
        return {d: ablated[d] - base_loss[d] for d in DOMAINS}

    random_experts = [e for e in t.randperm(GRANITE_EXPERTS, generator=t.Generator().manual_seed(0)).tolist()
                      if e != most_used][:3]
    ablations = {f"most used ({most_used})": loss_change(PROBE_LAYER, most_used)}
    for e in random_experts:
        ablations[f"random ({e})"] = loss_change(PROBE_LAYER, e)
    for name, change in ablations.items():
        print(f"{name:>18}:", {d: f"{v:+.4f}" for d, v in change.items()})

    fig, ax = plt.subplots(figsize=(8, 3))
    width = 0.2
    for k, (name, change) in enumerate(ablations.items()):
        ax.bar(np.arange(3) + (k - 1.5) * width, [change[d] for d in DOMAINS], width, label=name,
               color="#d1495b" if k == 0 else "#9aa5b1")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(xticks=range(3), xticklabels=DOMAINS, ylabel="loss change (nats)",
           title="Removing one expert at layer 12 of Granite-MoE")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Every bar is within about 0.01 nats of zero, against intact losses of 1.7 to 2.8 nats. Removing the most-used expert does no more than removing a random one; on code and arithmetic it can even lower the loss by a hair.
That's the same picture as the trained toy in Part 4: routes that clearly depend on the input, and no single expert the model can't do without.

Two readings fit. The experts may overlap so much that the next-best expert stands in, or one expert out of 8 per token is simply too small a cut to show. These single-expert numbers can't tell them apart; the quiz asks what happens when you cut deeper.
</details>

## Try it yourself

Type a sentence and see which experts layer 12 sends each token to. Does a number in the middle of a sentence go to the digit-enriched experts?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    my_sentence = "In 1969, 3 astronauts flew 384400 km to the moon."
    enc = granite_tokenizer(my_sentence, return_tensors="pt").to(real_device)
    picks = router_choices(granite, enc.input_ids, PROBE_LAYER)[0]
    top_digit_experts = set(enrichment.argsort(descending=True)[:4].tolist())
    for token_id, experts in zip(enc.input_ids[0].tolist(), picks.tolist()):
        marks = sum(e in top_digit_experts for e in experts)
        print(f"{granite_tokenizer.decode([token_id], clean_up_tokenization_spaces=False)!r:>12}  experts {sorted(experts)}  digit-enriched: {marks}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

In a trained 32-expert MoE, the router's choices depend on the kind of text: sums concentrate on fewer experts (load entropy 0.82) than stories do (0.93), and a handful of experts are enriched for digits.
Yet removing any single expert, even the most-used one, moves the loss by about 0.01 nats, the same as a random expert. Routes that look specialised don't make any one expert necessary.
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
You've built a router, capacity and router losses, trained toy MoEs, planted specialists, and removed experts from a real model. We ran two more experiments on Granite with the same code and haven't shown you either. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It shows you exactly which part of your picture is off.

**How it works.** Each question shows its change as a diff against a call you made in Part 5. Write your answers, and one sentence of reasoning for each, in the answer cell, without running anything new first. Then run `quiz.score(my_answers)` and open the **Reveal** dropdowns.

**Scoring.** The ranking earns one point per correctly ordered pair; the right interval earns full points and a neighbouring interval half. There are 6 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this quiz.
> ```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Cut a whole token's worth &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 5 you removed one expert at a time at layer 12 and every kind of text barely noticed.

**This question changes.** We move to layer 20 and remove the **8 most-used experts** there at once (most-used over all three kinds of text together), as many as a token normally uses. We run it on three fresh sets of texts (`seed` 0, 1 and 2).

```diff
- loss_change(PROBE_LAYER, most_used)
+ loss_change(20, eight_most_used_at_layer_20)   # texts from make_domain_texts(seed=s), s = 0, 1, 2
```

**Rank `CODE`, `PROSE` and `ARITHMETIC` by the mean rise in loss, smallest first, writing `=` for kinds within 0.02 nats of each other.** For example `PROSE < CODE = ARITHMETIC`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. How big is the biggest rise? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**Same experiment as Q1.** Take whichever kind of text rose most.

**What is its mean rise in loss, in nats?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.10 | 0.10 to 0.25 | 0.25 to 0.60 | above 0.60 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # a ranking such as "PROSE < CODE = ARITHMETIC"
    "Q2": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

quiz = Quiz({
    "Q1": Ranking("CODE < PROSE < ARITHMETIC"),
    "Q2": Interval("d", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: cut a whole token's worth</summary>

Rise in loss after removing layer 20's 8 most-used experts, text seeds 0, 1 and 2: **code 0.017, 0.014, 0.012** (mean 0.014), **prose 0.065, 0.075, 0.055** (mean 0.065), **arithmetic 0.33, 0.33, 0.35** (mean 0.34).

**Answer: CODE < PROSE < ARITHMETIC.**

**The mental model.** The usage plot showed arithmetic concentrating on fewer experts than prose or code.
"Most used over all text" is therefore weighted towards the experts sums rely on, and with all 8 of them gone, sums have no close substitute left, while stories and code had their routes spread over many other experts all along.
Concentrated routes made the cut land on arithmetic.

If you ranked prose highest, you used "prose has the highest loss" as "prose is the most fragile"; the intact loss doesn't say which experts a kind of text can do without.
</details>

<details>
<summary>Reveal - Q2: how big is the biggest rise?</summary>

Arithmetic rose by **0.33, 0.33 and 0.35 nats** (mean 0.34), against an intact loss of about 1.7.

**Answer: d.**

**The mental model.** One expert out of 32 was a ~0.01-nat cut because the next-best expert stood in. Remove a token's whole usual set and, for the kind of text that relied on them, the stand-ins are experts the router rated much lower.
The damage is real but not catastrophic: the attention layers and the other 23 MoE layers are untouched, which is why it isn't above 0.6.

If you chose a or b, you extrapolated "experts are replaceable" from one expert to eight. If you chose e, you expected a layer without its usual experts to break the model.
</details>

## The key runs

The cell below reruns both quiz experiments, prints the numbers the Reveals quote and checks them against the key above. It takes about 10 seconds on a GPU.

**What this quiz tested.** Whether load concentration (Part 5's usage plot) predicts where a large ablation lands, and whether "no single expert is necessary" survives a cut as large as a token's whole route.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    QUIZ_LAYER = 20
    key_runs = {"Q1": {name: [] for name in ("CODE", "PROSE", "ARITHMETIC")}}
    for s in (0, 1, 2):
        quiz_texts = make_domain_texts(n=48, seed=s)
        quiz_batches = encode_domains(granite_tokenizer, quiz_texts, real_device)
        routed = t.cat([
            router_choices(granite, enc.input_ids, QUIZ_LAYER)[enc.attention_mask.bool()] for enc in quiz_batches.values()
        ])
        top8 = t.bincount(routed.flatten(), minlength=GRANITE_EXPERTS).topk(GRANITE_TOP_K).indices.tolist()
        intact = loss_by_domain(granite, granite_tokenizer, quiz_texts)
        with ablate_experts(granite, QUIZ_LAYER, top8):
            cut = loss_by_domain(granite, granite_tokenizer, quiz_texts)
        for d in DOMAINS:
            key_runs["Q1"][d.upper()].append(cut[d] - intact[d])
    print("Q1", {k: [round(v, 3) for v in vs] for k, vs in key_runs["Q1"].items()})

if MAIN:
    def mean(values):
        return sum(values) / len(values)

    q1_means = {k: mean(v) for k, v in key_runs["Q1"].items()}
    biggest = max(q1_means.values())
    measured_key = {
        "Q1": Ranking.from_values(q1_means, eps=0.02).key_text,
        "Q2": "abcde"[sum(biggest >= edge for edge in (0.03, 0.10, 0.25, 0.60))],
    }
    print("measured key:", measured_key, f"(biggest mean rise {biggest:.3f})")
    for question, written in quiz.questions.items():
        points, _ = written.grade(measured_key[question])
        assert points == written.out_of, f"{question}: the key says {written.key_text}, the runs say {measured_key[question]}"
    print("The written key matches the key runs.")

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
## Limitations

- The task has five target values, three operations, one small decoder layer, and deliberately biased router initialization. It is a controlled model organism.
- The full-vocabulary uniform chance line is `1/15`; a classifier restricted to the five known target tokens would instead have `1/5` chance. This evaluator applies no such restriction.
- Current-token delexicalization removes direct operation-token identity but does not erase information in the causal prefix. Near-chance accuracy is therefore evidence about this generated stream, not a universal guarantee.
- The three seeds are genuine independent training repetitions, but three is still too few for population-level uncertainty claims. Expert identities are not aligned across seeds.
- Exhaustive interventions establish fixed-model dependence. They do not identify a unique mechanism when expert outputs can be redundant or compensatory.
- Padded expert buffers overstate optimized sparse-kernel work; accounting includes FFN and router matmuls, not GELU, bias, attention, communication, memory traffic, or wall-time parity.
- Finite capacity is allocated per forward call. Full-sequence and chunked decoding can retain different assignments; greedy cache tests use unbounded capacity.
- Switch top-1 uses its selected softmax probability; top-k with k greater than one uses a renormalized convention. The discrete selection is not differentiated.
- In this toy, attention alone can carry the previous value to the answer, which is why ablation is flat in the trained models. The planted control blocks that road on purpose (`restrict_planted_shortcuts`), so it is a model organism of specialisation, not a claim about how trained models behave.
- Parts 1 to 4 are CPU-only and use no external checkpoint. Part 5 uses one real model, one layer at a time, on templated text in three kinds; its usage and ablation numbers are for that text, not for Granite's training distribution.

## Further Research / Anomaly Hunting

- Increase `top_k` to 2 and compare Switch probability scaling with normalized multi-expert gates.
- Add independent seeds and align experts by behavior before aggregating route heatmaps.
- Replace padded expert loops with a segmented kernel and extend accounting to communication, memory traffic, and measured latency.
- Repeat the context-only assay on a stream with deliberately predictable operation schedules to see the control rise for a valid reason.

## Reading

- Shazeer et al., [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538)
- Fedus et al., [Switch Transformers](https://arxiv.org/abs/2101.03961)
- Zoph et al., [ST-MoE](https://arxiv.org/abs/2202.08906)

## What You Established

You established exact routing and capacity semantics, direct aux/z interpretation tests, current-token-delexicalized probing, all-position router accounting, dev-selected
exhaustive interventions, and repeated paired evidence from three independently trained models.
'''

