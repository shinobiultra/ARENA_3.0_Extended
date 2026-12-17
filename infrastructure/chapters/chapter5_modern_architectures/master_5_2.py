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
We'll train a small mixture-of-experts model on a task that mixes three operations on the values 0 to 4 (copy, add one, subtract one) and read its router.
It looks like a clean division of labour: the router sends 89% of the copy tokens to expert 0, 91% of the successor tokens to expert 1 and 84% of the predecessor tokens to expert 2. So expert 0 *does* copy, surely? Remove it and measure what copy loses.

This lesson is about the gap between where a router sends tokens and what its experts are needed for.
You'll build every piece of a sparse MoE layer, train it four ways, and then run one matched experiment that crosses a learned router against a hand-planted one with an attention "road" left open or closed, to find out when a routing map predicts an ablation map.
Then you'll take the same measurements on a real 32-expert model.

The toy is a 1-layer decoder with 3 experts, trained for 180 steps on each of 3 seeds. The router, capacity, dispatch, both router losses and the ablation measurement are yours to build, test and then use: every experiment on this page runs your code.

**In this section you will:**

- build a top-k router, finite capacity, dispatch and combine, the load-balancing and z-losses, and a measurement of what removing each expert costs;
- train four load-balancing/z-loss conditions over three seeds and ask whether accuracy can tell a balanced router from a collapsed one;
- run the signature experiment: learned and planted routers behind an open or closed attention road, with each routing map beside its ablation map and a no-expert control;
- read the routes of a real 32-expert MoE (Granite-3.1 1B-A400M) on code, prose and sums, and remove its experts with random experts as the control.

**Prerequisites:** [1.1] Transformers from Scratch and [5.1] Gemma from Scratch.

**Setup:** the toy parts (1️⃣ to 4️⃣) run on CPU in about two minutes, with no downloads. Part 5 downloads a 2.7 GB model and runs in about 3 GB of GPU memory in under a minute (on CPU it works, but takes a few minutes).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Route and admit tokens causally

A router scores every expert for every token and keeps the best one or few; a capacity limit then decides which of those requests fit. You'll write both, plus the dispatch and combine steps that move tokens into expert buffers and back, so that gradients still reach the router.

> ##### Learning Objectives
>
> - Implement Switch top-1 probability gates and normalized top-k with portable ties.
> - Allocate per-sequence causal capacity and preserve activation/gate gradients through dispatch and combination.

### 2️⃣ Build experts and router objectives

The experts are ordinary MLPs with their own weights. Two extra losses shape the router: one that spreads the load, and one that keeps its logits small.

> ##### Learning Objectives
>
> - Implement independent expert MLPs and the complete sparse layer.
> - Implement the load-balancing and z-losses, and the signed paired effects of a 2 x 2 experiment.

### 3️⃣ Compose and interrogate a sparse decoder

You'll stack the layer into a decoder with a KV cache, build the mixed-operation task, and write the tools for asking what the router knows and what each expert is needed for.

> ##### Learning Objectives
>
> - Compose blocks, cache validation and greedy generation, keeping finite-capacity boundaries explicit.
> - Build exact mixed streams, hide current operation tokens from probes, and measure the loss change when each expert is removed.

### 4️⃣ When does routing tell you what an expert does?

You'll train the toy four ways and find that accuracy looks the same however the router behaves. Then you'll run the lesson's signature experiment: a learned or hand-planted router, behind an attention road that is open or closed, with each routing map beside its ablation map.

> ##### Learning Objectives
>
> - Train paired load-balancing/z-loss conditions over three seeds and compare accuracy, load balance and ablation at one capacity.
> - Write a block whose attention can only reach the answer through the experts, and a router planted by hand.
> - Find when a routing map predicts an ablation map, with a no-expert control on the same figure.

### 5️⃣ Look inside a real MoE

The same measurements on Granite-3.1 1B-A400M, a 32-expert model nobody planted anything in.

> ##### Learning Objectives
>
> - Read a trained router's choices with a forward hook, and compare expert usage across kinds of text.
> - Remove experts from a real model and measure the loss, with random experts as the control.

### 🎯 Held-out Quiz

Predict five results you haven't run, on the toy and on Granite, then check them.

### ☆ Bonus

Limitations, open questions and the original papers.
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
    FACTORIAL_CONDITIONS,
    ROAD_CONDITIONS,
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
    prefix_only_operation_accuracy,
    RouterOutput,
    CapacityState,
    MoEForwardOutput,
    MoEConfig,
    ModelOutput,
    TrainingConfig,
    TrainingTrace,
    MixedSequenceStreams,
    AblationLossMap,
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
    use_block_class,
    plot_accuracy_hides_routing,
    plot_routing_vs_ablation,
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
in Part 4 the context-only probe scores near the best any prefix-only guesser can do (36.4%), not the leaked current-token score
```

</details>

<details><summary>Help</summary>

Use `nonzero(operation_mask, as_tuple=True)` to gather event rows and positions. Clone each source row, replace only its current operation token, and rely on causal attention to
exclude future tokens. Solve the ridge normal equation with `torch.linalg.solve`.

</details>

<details><summary>Interpretation</summary>

The operation token is a legitimate input to the model but an invalid feature for a probe whose target is that token's identity. This probe asks only whether the preceding context
predicts the current operation. That isn't hopeless: every row contains all three operations, so late in a row the one that hasn't appeared yet is more likely. Enumerating every
operation string shows the best prefix-only guess is right 36.4% of the time (`prefix_only_operation_accuracy(9)`), a little above 1/3. That, not 1/3, is the null the probe is compared with.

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
### Exercise 12 - measure what removing each expert costs

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Routing tells you where tokens *go*. To find out whether an expert is *needed*, remove it and measure the damage. You'll write the measurement we use for the rest of the lesson in two steps.

- `next_token_loss_by_regime(logits, sequences)` returns a `(3,)` tensor: the mean cross-entropy of the predictions made at copy, successor and predecessor tokens.
- `expert_ablation_loss_map(model, sequences, capacity_factor=None)` returns an `AblationLossMap` with `intact_loss` (that `(3,)` vector for the intact model) and `loss_change`, a `(3, n_experts)` tensor whose entry `[k, e]` is operation `k`'s loss with expert `e` removed (`ablate_experts=(e,)`) minus its intact loss.

Measure everything at **one** capacity: `capacity_factor=None` means the model's own `model.config.capacity_factor`, the setting its accuracy is reported at. Run the model with `moe_token_mask` set to the operation positions, as the training loop does.
We use loss rather than accuracy because a model can keep its argmax while losing most of its confidence, and loss sees that.

<details><summary>Hint</summary>

`model(inputs, capacity_factor=..., ablate_experts=(e,), moe_token_mask=mask).logits` gives the logits for one ablation. `F.cross_entropy(..., reduction="none")` gives a loss per position; average it over the positions whose input token is operation `k`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** in a one-layer top-1 MoE, suppose expert 2 receives none of the copy tokens. What must `loss_change[copy, 2]` be, and why?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def next_token_loss_by_regime(logits, sequences):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def next_token_loss_by_regime(logits: t.Tensor, sequences: t.Tensor) -> t.Tensor:
    """Mean cross-entropy at the copy, successor and predecessor tokens, shape (3,)."""

    inputs, targets = sequences[:, :-1], sequences[:, 1:]
    losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    labels = inputs - REGIME_TOKEN_OFFSET
    values = []
    for regime in range(len(REGIME_NAMES)):
        mask = labels.eq(regime)
        if not bool(mask.any()):
            raise ValueError(f"No {REGIME_NAMES[regime]} events are present in this evaluation stream.")
        values.append(losses[mask].mean())
    return t.stack(values)
# END SOLUTION


# EXERCISE
# @t.inference_mode()
# def expert_ablation_loss_map(model, sequences, capacity_factor=None):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def expert_ablation_loss_map(
    model: SparseMoETransformer,
    sequences: t.Tensor,
    capacity_factor: float | None = None,
) -> AblationLossMap:
    """Loss change per (operation, removed expert), all at one capacity: the model's own unless given."""

    factor = model.config.capacity_factor if capacity_factor is None else capacity_factor
    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)

    def loss(ablate_experts=()):
        logits = model(inputs, capacity_factor=factor, ablate_experts=ablate_experts, moe_token_mask=mask).logits
        return next_token_loss_by_regime(logits, sequences)

    intact = loss()
    change = t.stack([loss((expert,)) - intact for expert in range(model.config.n_experts)], dim=1)
    return AblationLossMap(intact, change)
# END SOLUTION

# HIDE
if MAIN:
    tests.test_next_token_loss_by_regime_matches_tokenwise_cross_entropy(next_token_loss_by_regime)
# END HIDE
# HIDE
if MAIN:
    tests.test_expert_ablation_loss_map_matches_direct_runs_at_the_models_capacity(expert_ablation_loss_map)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

`loss_change[copy, 2]` must be exactly 0. Removing expert 2 zeroes only the outputs of the tokens routed to it. In a one-layer model nothing downstream of the MoE reads another position, so a copy token that never visits expert 2 computes exactly what it did before.
So damage can only land where the routing points: if a fraction `r` of the copy tokens go to expert 2, `loss_change[copy, 2]` is `r` times the average damage to those tokens.
The map of damage is the map of routing, multiplied cell by cell by how much each expert matters to the tokens it gets. Part 4 is about that multiplier.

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
## Summary of 3️⃣

You composed blocks into a cached decoder (finite capacity is allocated per forward call, so only unbounded-capacity caching is exact).
You built mixed-operation streams with exact answers, a probe that can't see the current operation token, an expert-permutation symmetry check, and the measurement the rest of the lesson leans on: the loss change, per operation, when one expert is removed, at the model's own capacity.
Damage can only land where routing points; how much lands there is the open question.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ When does routing tell you what an expert does?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The experiment's plumbing

The experiments need a few pieces that are not the point of the lesson: unique mixed train, dev and final streams, an equal-width dense baseline, accuracy and entropy helpers, compute accounting and the plotting code.
They live in `utils.py`, and wherever they need something you built (your `make_regime_sequences`, your `SparseMoETransformer`, your `next_token_loss`) you hand it to them as an argument. Everything that trains or measures a model is on this page.

One thing to know about compute. The dense block gathers only graded operation positions before its FFN, while sparse experts execute their padded `(experts, capacity)` buffer.
Rounding each sequence's capacity up pads the sparse buffer to more slots than the dense block runs, so equal width is not equal executed work; the experiment below prints both counts.
The router linear layer also evaluates **all input positions**, including those excluded from expert capacity.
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

Every model in this part is trained by the loop below, on identical ordered batches for a given seed. Locate the task loss, aux loss, z-loss, `zero_grad`, `backward` and optimizer step before moving on. Training and every evaluation use the model's own `capacity_factor`.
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
    train_batches: t.Tensor,
    dev_sequences: t.Tensor,
) -> TrainingTrace:
    model.to(device).train()
    optimizer = t.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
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
## Accuracy can't see routing

For each of three seeds, one initialization is copied into four conditions: load-balancing loss and z-loss (`aux+z`), each alone, or `neither`.
The router's bias starts at 4 for expert 0 (`MoEConfig().router_bias_init`), so a router with nothing pushing back can collapse. A dense model with one FFN of the same width shares the initialization and the batches.
All models train for 180 steps at `capacity_factor=1.0`, and are measured at that same capacity on held-out final data.

For each sparse model we record accuracy, the load entropy of the router's choices, the fraction of tokens dropped for lack of room, and one causal number: the loss change when every token loses its own expert (from your `expert_ablation_loss_map`: summing `loss_change` over experts gives, for each operation, the average loss change of a token whose own expert is removed).
We also fit your context-only probe on the balanced model's dev data and score it on the final data, against the 36.4% a prefix-only guesser can reach and a shuffled-label control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

FACTORIAL_COEFFICIENTS = {
    "aux+z": (0.2, 1e-3),
    "aux-only": (0.2, 0.0),
    "z-only": (0.0, 1e-3),
    "neither": (0.0, 0.0),
}


def context_probe_accuracy(
    model: SparseMoETransformer, dev_sequences: t.Tensor, final_sequences: t.Tensor, seed: int
) -> tuple[float, float]:
    """Probe accuracy (fit on dev, scored on final) and the mean over 16 shuffled-label probes."""

    dev_features, dev_labels = delexicalized_router_event_features(model, dev_sequences)
    final_features, final_labels = delexicalized_router_event_features(model, final_sequences)
    weights = fit_router_probe(dev_features, dev_labels)
    accuracy = float(predict_router_probe(final_features, weights).eq(final_labels).float().mean())
    generator = t.Generator().manual_seed(seed)
    shuffled = []
    for _ in range(16):
        permuted = dev_labels[t.randperm(dev_labels.numel(), generator=generator)]
        shuffled_weights = fit_router_probe(dev_features, permuted)
        shuffled.append(float(predict_router_probe(final_features, shuffled_weights).eq(final_labels).float().mean()))
    return accuracy, float(np.mean(shuffled))


def run_factorial_experiment(seeds: Sequence[int] = (7, 19, 31), steps: int = 180) -> dict:
    """Train the four aux/z conditions and the dense control per seed, and measure them at one capacity."""

    rows, effects, probes = [], [], []
    example = {}
    for seed in seeds:
        training = TrainingConfig(steps=steps, seed=seed)
        streams = build_disjoint_mixed_streams(training, seed=seed, device=device, make_sequences=make_regime_sequences)
        sparse_models, dense = clone_factorial_models(MoEConfig(), seed=seed, model_class=SparseMoETransformer)
        final_inputs = streams.final_test_sequences[:, :-1]
        final_mask = final_inputs.ge(REGIME_TOKEN_OFFSET) & final_inputs.lt(DATA_TOKEN_OFFSET)
        measured = {}
        for name, model in sparse_models.items():
            aux_coefficient, z_coefficient = FACTORIAL_COEFFICIENTS[name]
            train_sparse_model(
                model,
                training,
                aux_coefficient=aux_coefficient,
                z_coefficient=z_coefficient,
                device=device,
                train_batches=streams.train_batches,
                dev_sequences=streams.dev_sequences,
            )
            capacity = model.config.capacity_factor
            accuracy, moe_output = evaluate_sparse(model, streams.final_test_sequences, capacity_factor=capacity)
            ablation = expert_ablation_loss_map(model, streams.final_test_sequences)  # the same capacity as accuracy
            measured[name] = {
                "accuracy": accuracy,
                "load_entropy": normalized_load_entropy(moe_output.capacity.requested_counts),
                "dropped_fraction": moe_output.capacity.dropped_fraction,
                "log_partition_rms": router_log_partition_rms(moe_output.router.logits, final_mask),
                "own_expert_loss_change": float(ablation.loss_change.sum(dim=1).mean()),
            }
            rows.append({"seed": seed, "condition": name, **measured[name]})
            if seed == seeds[0] and name == "aux+z":
                example = {
                    "dev_routing": routing_by_regime(model, streams.dev_sequences),
                    "loss_change": ablation.loss_change,
                    "accounting": measured_compute_accounting(model, moe_output, final_mask),
                }
        train_dense_model(
            dense,
            training,
            device=device,
            loss_fn=next_token_loss,
            train_batches=streams.train_batches,
            dev_sequences=streams.dev_sequences,
        )
        with t.no_grad():
            dense_accuracy = next_token_accuracy(dense(final_inputs, final_mask), streams.final_test_sequences)
        rows.append({"seed": seed, "condition": "dense", "accuracy": dense_accuracy})
        for outcome in ("load_entropy", "dropped_fraction", "log_partition_rms"):
            values = {name: measured[name][outcome] for name in FACTORIAL_CONDITIONS}
            effects.append({"seed": seed, "outcome": outcome, **paired_factorial_effects(values)})
        probes.append((seed, *context_probe_accuracy(sparse_models["aux+z"], streams.dev_sequences, streams.final_test_sequences, seed)))
    return {"rows": rows, "effects": effects, "probes": probes, "example": example}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the `neither` router starts biased toward expert 0 and nothing pushes it back; its `aux+z` twin has a load-balancing loss. How far apart will their accuracies on the final data be: more than 20 points, about 5 to 20, or under 2?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    factorial_started = time.perf_counter()
    factorial = run_factorial_experiment(seeds=(7, 19, 31))
    print(f"CPU wall time: {time.perf_counter() - factorial_started:.1f}s")
    columns = ("accuracy", "load_entropy", "dropped_fraction", "log_partition_rms", "own_expert_loss_change")
    print(f"{'condition':>10s}" + "".join(f"{c:>24s}" for c in columns))
    for name in (*FACTORIAL_CONDITIONS, "dense"):
        cells = []
        for column in columns:
            values = [row[column] for row in factorial["rows"] if row["condition"] == name and column in row]
            cells.append(f"{np.mean(values):>24.3f}" if values else f"{'-':>24s}")
        print(f"{name:>10s}" + "".join(cells))
    for outcome in ("load_entropy", "dropped_fraction", "log_partition_rms"):
        rows_for = [e for e in factorial["effects"] if e["outcome"] == outcome]
        print(f"paired effects on {outcome:>17s}: aux {[round(e['aux_main_effect'], 3) for e in rows_for]}, z {[round(e['z_main_effect'], 3) for e in rows_for]}")
    print(f"context-only probe on aux+z (seed, probe, shuffled labels): {[tuple(round(v, 3) for v in p) for p in factorial['probes']]}")
    print(f"best prefix-only guess: {prefix_only_operation_accuracy(9):.3f}")
    print("aux+z, seed 7, dev routing by operation (rows copy/successor/predecessor, columns experts):\n", factorial["example"]["dev_routing"])
    accounting = factorial["example"]["accounting"]
    print(f"executed FFN slots, sparse vs dense: {accounting['sparse_executed_ffn_slots']:.0f} vs {accounting['dense_executed_ffn_slots']:.0f}; router positions {accounting['router_evaluated_positions']:.0f}")
    accuracy_figure = plot_accuracy_hides_routing(
        factorial["rows"], root_dir / chapter / "exercises" / section / "media" / "accuracy_hides_routing.png"
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/accuracy_hides_routing.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

- **Panel A:** all five models get 0.99 to 1.00 of the final data right (chance is 1/15). The collapsed `neither` router (0.997 on average) does as well as the balanced `aux+z` one (0.994).
- **Panel B:** the routing is not alike at all. With a load-balancing loss the router's choices are spread evenly (load entropy 0.998 to 0.999). With neither loss every token goes to one expert (0.000) and 62.5% of the tokens are dropped for lack of room.
  `z-only` lands in between (0.353 on average) and varies from seed to seed.
  The paired effects say the same thing within each initialization: adding the aux loss raises load entropy by 0.73 to 0.91 and lowers the dropped fraction by 0.34 to 0.44 in every seed, and adding z-loss lowers the router's log-partition RMS by 1.7 to 2.0, which is what z-loss is for.
- **Panel C:** taking each token's own expert away costs it 0.04 to 0.09 nats on average, in every condition. The balanced router sends 89% of the copy tokens to expert 0 (printed above), and removing a token's expert barely matters.
- **The probe:** fit on dev and scored on final data, the context-only probe gets 0.33 to 0.35, below the 0.364 a prefix-only guesser can reach and level with its shuffled-label control.
  The router's state *before* the operation token carries no usable information about the operation: the routes are decided by the operation token itself.

So accuracy can't tell a collapsed router from a healthy one, and routes that look specialized don't make their experts necessary. The next section asks why.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature: when does a routing map predict an ablation map?

Panel C is the puzzle. The balanced router sends most copy tokens to one expert and most successor tokens to another, yet taking a token's own expert away costs it almost nothing. Two stories fit. Either the experts are interchangeable, or something other than the experts is answering.

There is a candidate for that something. The answer at an operation token needs the previous value, and attention is what brings it there.
But attention can do more than fetch: with one head per operation, each head's OV circuit can map the value it reads straight to `value`, `value + 1` or `value - 1` and write the answer into the residual stream. Call that the **attention road**.
If it exists, the experts can be skipped.

We'll test this with a matched 2 x 2 experiment. One factor is the router: **learned** (trained from a random start, as before) or **planted** (set by hand to send copy to expert 0, successor to expert 1 and predecessor to expert 2, then frozen).
The other is the road: **open** (the block you built) or **closed** (a block whose attention output goes only into the experts' input, never into the residual stream).
All four models start from the same initialization, see the same batches, train with the same loss (load balancing on; z-loss off, because a planted router's logits are large on purpose and z-loss would fight them) and are measured at the same capacity.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 13 - close the attention road

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `ClosedRoadBlock`, a subclass of your `MoETransformerBlock` with a new `forward` and no new parameters. Attention still runs, and its output still reaches the experts: the MoE reads `moe_norm(hidden + attention_output)`.
But the block returns `hidden + moe_output.output`, so the only way anything attention found can reach the logits is through an expert.

This rewiring needs no extra assumptions. In the open block, attention's output stays in the residual stream, where the final LayerNorm and the unembedding can read it.
In the closed block it never enters the residual stream at all, so nothing downstream can couple it back in; if every expert is removed, the block returns its input unchanged.

<details><summary>Hint</summary>

Copy your `MoETransformerBlock.forward` and change which tensor you add `moe_output.output` to.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class ClosedRoadBlock(MoETransformerBlock):
#     def forward(self, hidden, *, past_kv=None, token_mask=None, capacity_factor=None, force_expert=None, ablate_experts=()):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class ClosedRoadBlock(MoETransformerBlock):
    """Attention informs the experts but never writes to the residual stream."""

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
        moe_output = self.moe(
            self.moe_norm(hidden + attention_output),
            token_mask=token_mask,
            capacity_factor=capacity_factor,
            force_expert=force_expert,
            ablate_experts=ablate_experts,
        )
        return hidden + moe_output.output, cache, moe_output
# END SOLUTION

# HIDE
if MAIN:
    tests.test_closed_road_block_sends_attention_only_to_the_experts(ClosedRoadBlock)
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
### Exercise 14 - plant a router that sends each operation to its own expert

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Write `plant_operation_router(model)`. The router is a linear layer reading the (layer-normed) residual stream, so give each operation token a private direction in the embedding and make one router row read it:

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
### The matched experiment

`train_road_condition` builds one of the four models.
Both routers get the same planted operation-token embeddings, so the learned and planted models differ only in the router's weights; the closed models differ from the open ones only in the block's wiring (`use_block_class` swaps in your `ClosedRoadBlock` and keeps every weight).
`measure_road_model` then records, with your functions:

- **routing**: the fraction of each operation's tokens the router sends to each expert, on dev data;
- **ablation**: your `expert_ablation_loss_map` on the final data, and from it the loss change when each token loses its own expert;
- **the control**: accuracy with every expert removed, which says how much of the task the attention road can do alone;
- the fraction of operation tokens dropped for lack of room.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_road_condition(
    seed: int,
    *,
    routing: str,
    road: str,
    capacity_factor: float = 1.0,
    steps: int = 180,
    aux_coefficient: float = 0.2,
) -> tuple[SparseMoETransformer, MixedSequenceStreams]:
    """Train one cell of the 2 x 2: a learned or planted router, behind an open or closed attention road."""

    if routing not in ("learned", "planted") or road not in ("open", "closed"):
        raise ValueError("routing is 'learned' or 'planted'; road is 'open' or 'closed'.")
    t.manual_seed(seed)
    model = SparseMoETransformer(MoEConfig(capacity_factor=capacity_factor, router_bias_init=0.0))
    random_router = copy.deepcopy(model.blocks[0].moe.router.state_dict())
    plant_operation_router(model)  # both routings get the same operation-token embeddings
    if routing == "learned":
        model.blocks[0].moe.router.load_state_dict(random_router)  # back to its random start; it trains
    else:
        model.blocks[0].moe.router.requires_grad_(False)  # the hand-set router stays as planted
    if road == "closed":
        use_block_class(model, ClosedRoadBlock)
    training = TrainingConfig(steps=steps, seed=seed)
    streams = build_disjoint_mixed_streams(training, seed=seed, device=device, make_sequences=make_regime_sequences)
    train_sparse_model(
        model,
        training,
        aux_coefficient=aux_coefficient,
        z_coefficient=0.0,
        device=device,
        train_batches=streams.train_batches,
        dev_sequences=streams.dev_sequences,
    )
    return model, streams


def measure_road_model(model: SparseMoETransformer, streams: MixedSequenceStreams) -> dict:
    """Routing on dev data; ablation, accuracy and the no-expert control on final data, all at the model's capacity."""

    capacity = model.config.capacity_factor
    ablation = expert_ablation_loss_map(model, streams.final_test_sequences)
    accuracy, moe_output = evaluate_sparse(model, streams.final_test_sequences, capacity_factor=capacity)
    no_expert_accuracy, _ = evaluate_sparse(
        model, streams.final_test_sequences, capacity_factor=capacity, ablate_experts=range(model.config.n_experts)
    )
    return {
        "routing": routing_by_regime(model, streams.dev_sequences),
        "loss_change": ablation.loss_change,
        "own_expert_loss_change": float(ablation.loss_change.sum(dim=1).mean()),
        "accuracy": accuracy,
        "dropped_fraction": moe_output.capacity.dropped_fraction,
        "no_expert_accuracy": no_expert_accuracy,
    }

# HIDE
if MAIN:
    tests.test_planted_specialists_behind_a_closed_road_lose_their_own_operation(train_road_condition)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the planted router sends every copy token to expert 0 and no other token goes there. Behind the **open** road, how much will removing expert 0 raise the copy loss: under 0.5 nats, 0.5 to 2, or more than 2?
And in which of the four models will the red ablation map look like the blue routing map?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    road_started = time.perf_counter()
    road_results = {condition: [] for condition in ROAD_CONDITIONS}
    for seed in (7, 19, 31):
        for routing, road in ROAD_CONDITIONS:
            road_model, road_streams = train_road_condition(seed, routing=routing, road=road)
            road_results[(routing, road)].append(measure_road_model(road_model, road_streams))
    print(f"CPU wall time: {time.perf_counter() - road_started:.1f}s")
    for (routing, road), runs in road_results.items():
        print(
            f"{routing:>8s} router, road {road:>6s}: accuracy {[round(r['accuracy'], 3) for r in runs]}, "
            f"own-expert loss change {[round(r['own_expert_loss_change'], 3) for r in runs]}, "
            f"no-expert accuracy {[round(r['no_expert_accuracy'], 3) for r in runs]}, "
            f"dropped {[round(r['dropped_fraction'], 3) for r in runs]}"
        )
    for routing in ("learned", "planted"):
        paired = [
            closed["own_expert_loss_change"] - opened["own_expert_loss_change"]
            for opened, closed in zip(road_results[(routing, "open")], road_results[(routing, "closed")])
        ]
        print(f"{routing} router, closed minus open, same seed: {[round(d, 3) for d in paired]}")
    for (routing, road), runs in road_results.items():
        print(f"{routing}/{road}, seed 7 routing:\n{runs[0]['routing']}\nloss change:\n{runs[0]['loss_change']}")
    road_figure = plot_routing_vs_ablation(
        road_results, root_dir / chapter / "exercises" / section / "media" / "routing_vs_ablation.png"
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/routing_vs_ablation.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Read each blue and red pair as "where the router sends each operation" beside "what removing each expert costs each operation". The heatmaps are seed 7; the right-hand panels have every seed.

- **Open road (top row).** The planted router sends each operation to its own expert (0.95 to 1.00 on the diagonal), and the red map is nearly blank: removing the copy expert raises the copy loss by 0.078 nats.
  Over three seeds, a token that loses its own expert pays 0.07 to 0.34 nats behind a planted router and 0.02 to 0.08 behind a learned one.
  The control says why: with *every* expert removed, the open models still get 0.88 to 1.00 of the answers right. Attention answers on its own, and the experts are a spare road.
- **Closed road (bottom row).** Now the red map is a copy of the blue one, whatever the router did. The planted router's diagonal becomes a damage diagonal of 2.2 to 2.5 nats.
  The learned router didn't split the work by operation at all (it sends copy tokens to experts 1 and 2 in proportions 0.37 and 0.62), and the damage follows it cell by cell.
  A token that loses its own expert pays 1.9 to 3.0 nats, and with every expert removed accuracy falls to guessing among the five values (0.17 to 0.22).
- **Paired by seed,** closing the road raises the own-expert loss change by 1.86 to 2.07 nats for the learned router and by 2.17 to 2.68 for the planted one: in every seed, for both routers.
- The closed models are less accurate (0.79 to 0.90). At `capacity_factor=1.0` some tokens are dropped, and behind a closed road a dropped token has neither an expert nor attention to answer it.

So a routing map predicts an ablation map only when the experts are the only road to the answer, and whether the router was learned or planted doesn't decide it.
Exercise 12 showed why the *pattern* always matches where there is damage: removing an expert can only hurt the tokens routed to it. This experiment shows that the *amount* is set by the other roads.
"Expert 0 gets the copy tokens" and "expert 0 does copy" are different claims. Only an ablation, read beside a control for the other roads, tells them apart.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Train one cell of the experiment with your own settings and read its two maps. The default switches the load-balancing loss off for a learned router behind a closed road: the router is free to collapse, and the experts are the only road. This 180-step run takes a few seconds.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** with no load-balancing loss, will this router still use all three experts, and will its ablation map still follow its routing map?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    play_seed, play_routing, play_road, play_aux = 43, "learned", "closed", 0.0
    play_model, play_streams = train_road_condition(play_seed, routing=play_routing, road=play_road, aux_coefficient=play_aux)
    play_measures = measure_road_model(play_model, play_streams)
    print("routing (dev):\n", play_measures["routing"])
    print("loss change when removed (final):\n", play_measures["loss_change"])
    print({k: round(play_measures[k], 3) for k in ("accuracy", "own_expert_loss_change", "no_expert_accuracy")})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">routing (dev):
 tensor([[1., 0., 0.],
        [1., 0., 0.],
        [1., 0., 0.]])
loss change when removed (final):
 tensor([[1.0835, 0.0000, 0.0000],
        [1.0728, 0.0000, 0.0000],
        [1.1303, 0.0000, 0.0000]])
{'accuracy': 0.495, 'own_expert_loss_change': 1.096, 'no_expert_accuracy': 0.185}</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

With nothing to balance it, this router collapsed onto expert 0, and the ablation map is that same single column: the map still follows the routing, because the experts are still the only road. The accuracy of 0.495 is what the collapse costs.
One expert has room for a third of a sequence's operation tokens at `capacity_factor=1.0`, so most tokens are dropped, and behind a closed road a dropped token can only guess. Try `play_aux = 0.2`, or `play_road = "open"`, and compare.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Four ways of training the router, from balanced to fully collapsed, all score 0.99 to 1.00, and removing each token's own expert costs 0.04 to 0.09 nats. Accuracy can't see routing, and neither can a single ablation on its own.
- The matched 2 x 2 shows when routing predicts function.
  Behind an open attention road a token that loses its own expert pays 0.02 to 0.34 nats, even behind a perfect planted router; behind a closed road it pays 1.9 to 3.0 nats, for learned and planted routers alike.
  The no-expert control (0.88 to 1.00 open, about 0.2 closed) shows the road is the reason.
- A router's traffic is a description. Necessity is a causal claim, and it needs an ablation plus a control for the other roads.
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
    plot_quiz_runs,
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

Every bar is within about 0.013 nats of zero, against intact losses of 1.7 to 2.8 nats. Removing the most-used expert (13) raises the arithmetic loss by 0.0105 and *lowers* the code loss by 0.0124; the three random experts move the losses by up to 0.0077.
Popular or not, no single expert here is one the model can't do without.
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
Yet removing any single expert, even the most-used one, moves the loss by about 0.01 nats, close to what a random expert does. Routes that look specialised don't make any one expert necessary, just as behind the toy's open road.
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
You've built a router, capacity and router losses, crossed learned and planted routers with an open and a closed attention road, and removed experts from a real model. We ran five more experiments with the same code and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It shows you exactly which part of your picture is off.

**How it works.** Each question shows its change as a diff against a call you made in this lesson. The questions are independent: none needs another's answer.
Write your answers, and one sentence of reasoning for each, in the answer cell, without running anything new first. Then run `quiz.score(my_answers)` and open the **Reveal** dropdowns.

**Scoring.** The ranking earns one point per correctly ordered pair; the right interval earns full points and any other interval nothing. There are 16 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A router that agrees with itself &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Exercise 5 a balanced router had load-balancing loss 1 and a fully collapsed one more than 2.8.

**This question changes.** Every one of 12 tokens gets the router probabilities `[0.5, 0.25, 0.25]` over 3 experts, so every top-1 choice is expert 0.

```diff
- load_balancing_loss(balanced_probabilities, balanced_choices)
+ load_balancing_loss(t.tensor([[0.5, 0.25, 0.25]]).repeat(12, 1), t.zeros(12, 1, dtype=t.long))
```

**What does your `load_balancing_loss` return?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 1.0 | 1.0 to 1.4 | 1.4 to 2.0 | 2.0 to 2.8 | 2.8 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. An open road with room for everyone &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Behind the open road, the planted router's specialists barely mattered: a token that lost its own expert paid 0.07 to 0.34 nats. Every model trained and was measured at `capacity_factor=1.0`.

**This question changes.** The same planted router behind the same open road, but trained and measured with unlimited capacity, so no token is ever dropped. Five new seeds (11, 23, 47, 59 and 71).

```diff
- train_road_condition(seed, routing="planted", road="open")
+ train_road_condition(seed, routing="planted", road="open", capacity_factor=math.inf)
```

**What is the mean, over the five seeds, of the loss change when each token loses its own expert (`own_expert_loss_change`), in nats?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.3 | 0.3 to 0.7 | 0.7 to 1.5 | 1.5 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Cut a whole token's worth &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 5 you removed one expert at a time at layer 12, and every kind of text barely noticed.

**This question changes.** We move to layer 20 and remove the **8 most-used experts** there at once, as many as a token normally uses.
"Most used" is counted over all three kinds of text together, on one set of texts (`seed=100`); the loss is then measured on three other sets (`seed` 101, 102 and 103).

```diff
- loss_change(PROBE_LAYER, most_used)
+ loss_change(20, eight_most_used_at_layer_20)   # chosen on make_domain_texts(seed=100), measured on seeds 101 to 103
```

**Rank `CODE`, `PROSE` and `ARITHMETIC` by the mean rise in loss, smallest first, writing `=` for kinds within 0.02 nats of each other.** For example `PROSE < CODE = ARITHMETIC`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. One expert from every layer &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Removing the most-used expert at layer 12 moved every kind of text by about 0.01 nats.

**This question changes.** We remove the most-used expert of **every** layer at the same time: one expert in each of Granite's 24 MoE layers, each chosen on the `seed=100` texts. The loss is measured on seeds 101, 102 and 103.

```diff
- with ablate_experts(granite, PROBE_LAYER, most_used):
+ with ExitStack() as stack:
+     for layer in range(GRANITE_LAYERS):
+         stack.enter_context(ablate_experts(granite, layer, most_used_at[layer]))
```

**By how much does the prose loss rise, averaged over the three sets of texts, in nats?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.3 | 0.3 to 0.6 | 0.6 to 1.2 | 1.2 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A closed road with half the room &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** Behind the closed road, the planted model got 0.89 to 0.90 of the final answers right at `capacity_factor=1.0`.

**This question changes.** The same planted router behind the same closed road, trained and measured at `capacity_factor=0.5`. Five new seeds (11, 23, 47, 59 and 71).

```diff
- train_road_condition(seed, routing="planted", road="closed")
+ train_road_condition(seed, routing="planted", road="closed", capacity_factor=0.5)
```

**What is its mean accuracy on the final data over the five seeds?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.5 | 0.5 to 0.65 | 0.65 to 0.85 | 0.85 or more |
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
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # a ranking such as "PROSE < CODE = ARITHMETIC"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

quiz = Quiz({
    "Q1": Interval("c", points=2),
    "Q2": Interval("e", points=3),
    "Q3": Ranking("CODE < PROSE < ARITHMETIC"),
    "Q4": Interval("b", points=4),
    "Q5": Interval("d", points=4),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a router that agrees with itself</summary>

Your `load_balancing_loss` returns **1.5**.

**Answer: c.**

**The mental model.** The loss is `n_experts * sum(importance * load)`: importance is the mean router probability per expert, `[0.5, 0.25, 0.25]`, and load is the fraction of top-1 choices, `[1, 0, 0]`. So it is `3 * 0.5 * 1 = 1.5`.
The hard choices are fully collapsed, but the router still gives half its probability to the other two experts, and the loss counts that probability. It reaches 3 only when the probabilities collapse too.

If you chose e, you read "every token goes to expert 0" as the worst case; the loss is a product, and its soft half was far from collapsed. If you chose b, you probably averaged a balanced 1 with a collapsed 3 by eye.
</details>

<details>
<summary>Reveal - Q2: an open road with room for everyone</summary>

With unlimited capacity, a token that loses its own expert pays **4.08, 3.52, 3.33, 3.92 and 4.90** nats over seeds 11, 23, 47, 59 and 71 (mean **3.95**). With every expert removed, these models get **0.19 to 0.43** of the answers right, against 0.88 to 1.00 for the same open road at `capacity_factor=1.0`.

**Answer: e.**

**The mental model.** The attention road isn't a fact about the wiring; training builds it when it needs it.
At `capacity_factor=1.0` the planted open-road models drop 11 to 13% of the operation tokens (printed in Part 4), and a dropped token can only be answered by attention.
So training teaches attention to answer on its own, and once it can, the experts become a spare road.
With unlimited capacity no token is ever dropped, the expert is always there, and nothing pushes attention to do the job alone. Same wiring, same router, and now the experts are needed.

If you chose a or b, you took "open road means the experts are optional" from Part 4 as a property of the architecture. The no-expert control is what tells you which roads a *trained* model actually uses.
</details>

<details>
<summary>Reveal - Q3: cut a whole token's worth</summary>

Rise in loss after removing layer 20's 8 most-used experts (chosen on the `seed=100` texts), on texts 101, 102 and 103: **code 0.012, 0.007, 0.009**, **prose 0.058, 0.066, 0.066**, **arithmetic 0.351, 0.352, 0.331**.

**Answer: CODE < PROSE < ARITHMETIC.**

**The mental model.** The usage plot showed arithmetic concentrating on fewer experts than prose or code.
"Most used over all text" is therefore weighted towards the experts sums rely on, and with all 8 of them gone, sums have no close substitute left, while stories and code had their routes spread over many other experts all along.
Concentrated routes made the cut land on arithmetic. The experts were chosen on different texts from the ones measured, so this isn't the cut fitting its own data.

If you ranked prose highest, you used "prose has the highest loss" as "prose is the most fragile"; the intact loss doesn't say which experts a kind of text can do without.
</details>

<details>
<summary>Reveal - Q4: one expert from every layer</summary>

Removing each layer's most-used expert, all 24 at once, raised the prose loss by **0.158, 0.150 and 0.163** nats on texts 101, 102 and 103 (mean **0.157**). Code and arithmetic rose by about as much (code 0.188 to 0.196, arithmetic 0.149 to 0.161). The control, one random expert removed from every layer, raised prose by **0.151, 0.160 and 0.136**.

**Answer: b.**

**The mental model.** One expert at one layer cost about 0.01 nats, close to noise. Twenty-four such cuts together cost more than ten times that, on every kind of text, not only the one an expert seemed to serve.
The control says this isn't about which experts you pick: a random expert from every layer cost prose anywhere from 0.00 to 0.16 over the three draws in the key runs below nats, depending on the draw.
Each cut makes some tokens settle for their ninth-favourite expert in that layer; one layer's stand-in is nearly as good, but the small errors pile up through 24 layers.
"No single expert is necessary" is a statement about one cut at a time, not about the experts as a group.

If you chose a, you treated one negligible cut as evidence that every combination of such cuts is negligible. If you chose c or above, you expected a layer without its favourite expert to break; the other 31 experts still stand in at every layer.
</details>

<details>
<summary>Reveal - Q5: a closed road with half the room</summary>

The planted closed-road models at `capacity_factor=0.5` get **0.740, 0.749, 0.750, 0.752 and 0.746** of the final answers right over seeds 11, 23, 47, 59 and 71 (mean **0.748**). On average **31.3%** of the operation tokens are dropped.

**Answer: d.**

**The mental model.** Behind a closed road, a dropped token has neither an expert nor attention: it can only guess among the five values, which is right about 20% of the time (the no-expert control in Part 4). A token that gets its expert is almost always right.
So accuracy is close to `(1 - dropped) * 1 + dropped * 0.2`: with 31.3% dropped that gives 0.75, against the measured 0.748.
Halving the capacity mostly moves the dropped fraction, and the prediction is arithmetic once you know nothing else can answer.

If you chose e, you expected capacity not to matter, which is true behind an open road but not a closed one. If you chose c or below, you expected the missing capacity to cost more than the tokens it drops.
</details>

## The key runs

The cell below reruns all five quiz experiments, prints the numbers the Reveals quote, checks them against the key above, and repeats the four measured questions on two more sets of seeds and texts to show the key doesn't hang on one draw.
It takes about two minutes (the toy models train on the CPU).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from contextlib import ExitStack


def interval_letter(value: float, edges: Sequence[float]) -> str:
    """The interval a to e that `value` falls in; each interval includes its lower edge."""
    return "abcde"[sum(value >= edge for edge in edges)]


QUIZ_EDGES = {"Q1": (1.0, 1.4, 2.0, 2.8), "Q2": (0.1, 0.3, 0.7, 1.5), "Q4": (0.1, 0.3, 0.6, 1.2), "Q5": (0.3, 0.5, 0.65, 0.85)}
QUIZ_LAYER = 20


def toy_quiz_runs(seeds: Sequence[int]) -> dict[str, list[float]]:
    """Q2 and Q5 for each seed: the planted open road at unlimited capacity, the planted closed road at 0.5."""
    runs = {"Q2": [], "Q2_no_expert": [], "Q5": [], "Q5_dropped": []}
    for seed in seeds:
        model, streams = train_road_condition(seed, routing="planted", road="open", capacity_factor=math.inf)
        measures = measure_road_model(model, streams)
        runs["Q2"].append(measures["own_expert_loss_change"])
        runs["Q2_no_expert"].append(measures["no_expert_accuracy"])
        model, streams = train_road_condition(seed, routing="planted", road="closed", capacity_factor=0.5)
        accuracy, moe_output = evaluate_sparse(model, streams.final_test_sequences, capacity_factor=0.5)
        runs["Q5"].append(accuracy)
        runs["Q5_dropped"].append(moe_output.capacity.dropped_fraction)
    return runs


def granite_usage(texts: dict[str, list[str]]) -> t.Tensor:
    """How often each layer's router picks each expert over all three kinds of text, shape (layers, experts)."""
    counts = t.zeros(GRANITE_LAYERS, GRANITE_EXPERTS, dtype=t.long)
    captured = {}
    handles = [  # router_choices for every layer in one forward pass
        moe_block(granite, layer).router.register_forward_hook(
            lambda module, inputs, output, layer=layer: captured.__setitem__(layer, output[2])
        )
        for layer in range(GRANITE_LAYERS)
    ]
    try:
        for enc in encode_domains(granite_tokenizer, texts, real_device).values():
            with t.inference_mode():
                granite(enc.input_ids)
            real_tokens = enc.attention_mask.bool().reshape(-1)
            for layer in range(GRANITE_LAYERS):
                picks = captured[layer][real_tokens]
                counts[layer] += t.bincount(picks.flatten(), minlength=GRANITE_EXPERTS).cpu()
    finally:
        for handle in handles:
            handle.remove()
    return counts


def granite_quiz_runs(selection_seed: int, evaluation_seeds: Sequence[int]) -> dict[str, dict[str, list[float]]]:
    """Q3 and Q4: experts chosen on one set of texts, loss changes measured on others."""
    usage_counts = granite_usage(make_domain_texts(n=48, seed=selection_seed))
    top8 = usage_counts[QUIZ_LAYER].topk(GRANITE_TOP_K).indices.tolist()
    most_used_at = usage_counts.argmax(dim=1).tolist()
    generator = t.Generator().manual_seed(selection_seed)
    random_at = [  # the control for Q4: one random expert per layer, never that layer's most-used one
        (most + int(t.randint(1, GRANITE_EXPERTS, (1,), generator=generator))) % GRANITE_EXPERTS for most in most_used_at
    ]
    runs = {question: {d.upper(): [] for d in DOMAINS} for question in ("Q3", "Q4", "Q4_random")}
    for seed in evaluation_seeds:
        texts = make_domain_texts(n=48, seed=seed)
        intact = loss_by_domain(granite, granite_tokenizer, texts)
        with ablate_experts(granite, QUIZ_LAYER, top8):
            cut = loss_by_domain(granite, granite_tokenizer, texts)
        with ExitStack() as stack:
            for layer, expert in enumerate(most_used_at):
                stack.enter_context(ablate_experts(granite, layer, expert))
            every = loss_by_domain(granite, granite_tokenizer, texts)
        with ExitStack() as stack:
            for layer, expert in enumerate(random_at):
                stack.enter_context(ablate_experts(granite, layer, expert))
            every_random = loss_by_domain(granite, granite_tokenizer, texts)
        for d in DOMAINS:
            runs["Q3"][d.upper()].append(cut[d] - intact[d])
            runs["Q4"][d.upper()].append(every[d] - intact[d])
            runs["Q4_random"][d.upper()].append(every_random[d] - intact[d])
    return runs


def mean(values):
    return sum(values) / len(values)


if MAIN:
    quiz_started = time.perf_counter()
    if real_device.type == "cuda":
        t.cuda.reset_peak_memory_stats()
    one_sided = load_balancing_loss(t.tensor([[0.5, 0.25, 0.25]]).repeat(12, 1), t.zeros(12, 1, dtype=t.long))
    key_runs = {"Q1": float(one_sided)}
    toy_sets = {"key": (11, 23, 47, 59, 71), "check 1": (101, 113, 127, 139, 151), "check 2": (211, 223, 227, 229, 233)}
    granite_sets = {"key": (100, (101, 102, 103)), "check 1": (200, (201, 202, 203)), "check 2": (300, (301, 302, 303))}
    toy_runs = {name: toy_quiz_runs(seeds) for name, seeds in toy_sets.items()}
    granite_runs = {name: granite_quiz_runs(*seeds) for name, seeds in granite_sets.items()}
    print(f"Q1 load-balancing loss: {key_runs['Q1']:.4f}")
    for name in toy_sets:
        print(f"{name:>8} Q2 own-expert loss change: {[round(v, 3) for v in toy_runs[name]['Q2']]}, mean {mean(toy_runs[name]['Q2']):.3f}; no-expert accuracy {[round(v, 3) for v in toy_runs[name]['Q2_no_expert']]}")
        print(f"{name:>8} Q5 accuracy: {[round(v, 3) for v in toy_runs[name]['Q5']]}, mean {mean(toy_runs[name]['Q5']):.3f}; dropped {mean(toy_runs[name]['Q5_dropped']):.3f}")
    for name in granite_sets:
        for question in ("Q3", "Q4", "Q4_random"):
            print(f"{name:>8} {question}:", {d: [round(v, 3) for v in vs] for d, vs in granite_runs[name][question].items()})
    print(f"Quiz runs: {time.perf_counter() - quiz_started:.0f}s" + (
        f", peak GPU memory {t.cuda.max_memory_allocated() / 2**30:.1f} GB" if real_device.type == "cuda" else ""))

if MAIN:
    def measured_key(toy: dict, granite_part: dict) -> dict[str, str]:
        return {
            "Q1": interval_letter(key_runs["Q1"], QUIZ_EDGES["Q1"]),
            "Q2": interval_letter(mean(toy["Q2"]), QUIZ_EDGES["Q2"]),
            "Q3": Ranking.from_values({d: mean(v) for d, v in granite_part["Q3"].items()}, eps=0.02).key_text,
            "Q4": interval_letter(mean(granite_part["Q4"]["PROSE"]), QUIZ_EDGES["Q4"]),
            "Q5": interval_letter(mean(toy["Q5"]), QUIZ_EDGES["Q5"]),
        }

    for name in toy_sets:
        key = measured_key(toy_runs[name], granite_runs[name])
        print(f"{name:>8} key:", key)
        for question, written in quiz.questions.items():
            points, _ = written.grade(key[question])
            assert points == written.out_of, f"{question} ({name} runs): the key says {written.key_text}, the runs say {key[question]}"
    print("The written key matches the key runs and both check runs.")

    quiz_figure = plot_quiz_runs(
        [
            {"title": "Q1: load-balancing loss", "ylabel": "loss", "values": {"computed": [key_runs["Q1"]]},
             "edges": QUIZ_EDGES["Q1"], "key": "c", "ylim": (0.5, 3.3)},
            {"title": "Q2: planted, open road, unlimited capacity", "ylabel": "own-expert loss change (nats)",
             "values": {name: runs["Q2"] for name, runs in toy_runs.items()}, "edges": QUIZ_EDGES["Q2"], "key": "e",
             "ylim": (0.03, 8.0), "log": True},
            {"title": "Q3: layer 20, 8 most-used removed", "ylabel": "rise in loss (nats)",
             "values": granite_runs["key"]["Q3"]},
            {"title": "Q4: most-used expert removed in every layer", "ylabel": "prose: rise in loss (nats)",
             "values": {name: runs["Q4"]["PROSE"] for name, runs in granite_runs.items()}, "edges": QUIZ_EDGES["Q4"],
             "key": quiz.questions["Q4"].key, "ylim": (0.02, 2.5), "log": True},
            {"title": "Q5: planted, closed road, capacity 0.5", "ylabel": "accuracy on final data",
             "values": {name: runs["Q5"] for name, runs in toy_runs.items()}, "edges": QUIZ_EDGES["Q5"], "key": "d",
             "ylim": (0.1, 1.0)},
        ],
        root_dir / chapter / "exercises" / section / "media" / "quiz_runs.png",
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

One panel per question. Each dot is one run: a seed for the toy questions, a set of texts for the Granite ones. The bars are means. Where a question has intervals, the letters on the right name them and the green band is the answer.
Q2, Q4 and Q5 show the key runs beside the two check runs; Q3 shows the three kinds of text on the key texts.

What to notice: Q1 is a single exact number. In Q2 the seeds spread from about 2 to 5 nats, but every one sits well above the 1.5 edge, so the answer doesn't hang on the draw.
Q3's three kinds of text are separated far more than the 0.02 tie margin. Q4's three sets of texts land within about 0.02 nats of each other, and Q5's fifteen models between 0.73 and 0.76, far from any edge.

</details>

**What this quiz tested.**

- Q1: reading the load-balancing loss as importance times load, not as a collapse alarm.
- Q2: whether the attention road is a fact about the architecture or something training learns when tokens are dropped.
- Q3: whether load concentration (Part 5's usage plot) predicts where a large ablation lands.
- Q4: whether "no single expert is necessary" adds up when the small cuts are made in every layer at once.
- Q5: what capacity costs when the experts are the only road.

**Try it yourself.** Train the planted open road at `capacity_factor=0.5` and compare its own-expert loss change with Q2's: more dropping during training should mean a stronger attention road.
'''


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
- Current-token delexicalization removes direct operation-token identity but does not erase information in the causal prefix: a prefix-only guesser can reach 36.4% here. A probe at that level is evidence about this generated stream, not a universal guarantee.
- The three seeds are genuine independent training repetitions, but three is still too few for population-level uncertainty claims. Expert identities are not aligned across seeds.
- Ablation establishes fixed-model dependence. It does not identify a unique mechanism when expert outputs can be redundant or compensatory.
- In a one-layer top-1 model with no rerouting, removing an expert can only hurt the tokens routed to it, so an ablation map can't disagree with its routing map about *where* damage lands; the 2 x 2 tests *how much*.
  Deeper models, top-k > 1 and rerouting after ablation (as in Part 5) break that guarantee.
- The closed road is a deliberate rewiring, not a claim about how trained models behave. It removes attention's direct write to the residual stream (and with it any coupling through the final LayerNorm), so the experts are the only road by construction.
- Padded expert buffers overstate optimized sparse-kernel work; accounting includes FFN and router matmuls, not GELU, bias, attention, communication, memory traffic, or wall-time parity.
- Finite capacity is allocated per forward call. Full-sequence and chunked decoding can retain different assignments; greedy cache tests use unbounded capacity.
- Switch top-1 uses its selected softmax probability; top-k with k greater than one uses a renormalized convention. The discrete selection is not differentiated.
- Parts 1 to 4 are CPU-only and use no external checkpoint. Part 5 uses one real model, one layer at a time, on templated text in three kinds; its usage and ablation numbers are for that text, not for Granite's training distribution.

## Further Research / Anomaly Hunting

- Increase `top_k` to 2 and compare Switch probability scaling with normalized multi-expert gates.
- Add independent seeds and align experts by behavior before aggregating route heatmaps.
- Replace padded expert loops with a segmented kernel and extend accounting to communication, memory traffic, and measured latency.
- Repeat the context-only assay on a stream with deliberately predictable operation schedules to see the control rise for a valid reason.
- Open the road part way: scale attention's write to the residual stream by a factor between 0 and 1 and find where the own-expert loss change collapses.
- Train the open-road models at `capacity_factor=math.inf` and at 0.5, and track the no-expert accuracy during training: does the attention road appear only when tokens are dropped?

## Reading

- Shazeer et al., [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538)
- Fedus et al., [Switch Transformers](https://arxiv.org/abs/2101.03961)
- Zoph et al., [ST-MoE](https://arxiv.org/abs/2202.08906)

## What You Established

You built a sparse MoE layer from the router to the combine step, trained it with and without its router losses, and found that accuracy can't tell a collapsed router from a balanced one.
The matched 2 x 2 showed when a routing map predicts an ablation map: when the experts are the only road to the answer, whether the router was learned or planted. On Granite, the same measurements found input-dependent routes and no single expert the model couldn't do without.
'''

