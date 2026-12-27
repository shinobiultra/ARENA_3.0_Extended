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
In one training run it looks like a clean division of labour: the router sends 89% of the copy tokens to expert 0, 91% of the successor tokens to expert 1 and 84% of the predecessor tokens to expert 2.
(Other random starts split the work less neatly: over three of them, the favourite expert of an operation gets 38% to 91% of its tokens.) So in that tidy run expert 0 *does* copy, surely?

Take expert 0 away and look at the copy tokens. How much probability does the model still give the right answer? Three things could happen:

- it falls to about 0.2, a guess among the five values: the expert was doing the work;
- it hardly changes: something else in the model can copy too;
- it falls, but stays far above a guess: the work is shared.

Where a router sends its tokens and what its experts are needed for are two questions, and in this lesson you'll measure both.
You'll build every piece of a sparse MoE layer, train it four ways, and compare learned and hand-planted routers with an attention "road" around the experts left open or closed.
Then comes the main experiment. Halfway through training you'll change one setting, and follow three things step by step: how accurate the model is, where it sends its tokens, and how much it could still do with no experts at all.
Finally you'll take the same measurements on a real 32-expert model.

The toy is a 1-layer decoder with 3 experts, trained for 180 steps at a time on several seeds. The router, capacity, dispatch, both router losses and the ablation measurement are yours to build, test and then use: every experiment on this page runs your code.

**In this section you will:**

- build a top-k router, finite capacity, dispatch and combine, the load-balancing and z-losses, and a measurement of what removing each expert costs;
- train four load-balancing/z-loss conditions over three seeds and ask whether accuracy can tell a balanced router from a collapsed one;
- put a routing map beside the damage from removing each expert, for learned and planted routers behind an open or closed attention road;
- run the signature experiment: change the capacity halfway through training, and draw accuracy, routing and accuracy without experts over the whole run, next to a control that never switches;
- explain what you saw, and test your explanation with one more training run that could prove it wrong;
- read the routes of a real 32-expert MoE (Granite-3.1 1B-A400M) on code, prose and sums, and remove its experts with random experts as the control.

**Prerequisites:** [1.1] Transformers from Scratch and [5.1] Gemma from Scratch.

**Setup:** the toy parts (1️⃣ to 4️⃣) need no downloads and run on one CPU core, in about five minutes on a busy laptop and less on an idle one. Part 5 downloads a 2.7 GB model and runs in about 3 GB of GPU memory in under a minute (on CPU it works, but takes a few minutes).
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
> - Implement a top-k router that the task loss can train, with ties that break the same way on every machine.
> - Allocate per-sequence causal capacity and preserve activation/gate gradients through dispatch and combination.

### 2️⃣ Build experts and router objectives

The experts are ordinary MLPs with their own weights. Two extra losses shape the router: one that spreads the load, and one that keeps its logits small.

> ##### Learning Objectives
>
> - Implement independent expert MLPs and the complete sparse layer.
> - Implement the load-balancing loss and the z-loss, and say what each one can see.

### 3️⃣ Compose and interrogate a sparse decoder

You'll stack the layer into a small decoder, build the mixed-operation task and train on it once. Then you'll write the measurement that asks what each expert is needed for.

> ##### Learning Objectives
>
> - Compose a decoder block with attention and your MoE, and stack it into a model.
> - Build mixed streams with exact answers, and measure the loss change when each expert is removed.

### 4️⃣ When does routing tell you what an expert does?

You'll train the toy four ways and ask how much its accuracy can tell you about its router.
Then you'll plant a router by hand, close the attention road, and compare where tokens go with what removing each expert costs.
In the signature experiment you'll switch the capacity halfway through training and write the measurement, the control and the figure yourself. A capacity sweep then removes each road in turn.

> ##### Learning Objectives
>
> - Train paired load-balancing/z-loss conditions over three seeds and compare accuracy, load balance and ablation at one capacity.
> - Write a block whose attention can only reach the answer through the experts, and a router planted by hand.
> - Say what a routing map can and can't tell you about an ablation map.
> - Measure over training how much a model needs its experts, with a control that never switches, and test your explanation with a run that could prove it wrong.
> - Find out what a trained model relies on by ablating both of its roads, varying capacity in training and in measurement separately.

### 5️⃣ Look inside a real MoE

The same measurements on Granite-3.1 1B-A400M, a 32-expert model nobody planted anything in.

> ##### Learning Objectives
>
> - Read a trained router's choices with a forward hook, and compare expert usage across kinds of text.
> - Remove experts from a real model and measure the loss, with random experts as the control.

### 🎯 Held-out Quiz

Predict five results you haven't run, on the toy and on Granite, then check them.

### ☆ Bonus

Six more exercises: cached generation, forcing every token through one expert, expert-label symmetry, paired effects, counting the work, and a probe of what the router knows before it sees the operation. Then limitations, open questions and the original papers.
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
from contextlib import contextmanager
from dataclasses import replace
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
    use_block_class,
    plot_four_conditions,
    plot_routing_and_damage,
    plot_learned_shortcut,
)

if MAIN:
    t.set_num_threads(1)  # the toy models are so small that extra threads only slow them down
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
## Cold open: how does the router learn?

A router picks experts with a top-k, and top-k is a discrete choice: nudge a logit a little and the same experts win, so no gradient flows through the choice itself. The router can only learn through the **gates**, the numbers that multiply the chosen experts' outputs.

With `top_k=2` a natural choice is to keep the two largest probabilities and rescale them to sum to one. For router probabilities `[0.5, 0.3, 0.2]` that gives gates `[0.625, 0.375]`, and raising expert 0's logit raises its gate at expert 1's expense.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** now apply the same rule, "keep the winner and rescale to sum to one", with `top_k=1` and probabilities `[0.6, 0.3, 0.1]`. What is the gate, and what is its gradient with respect to the router's logits? What would you use as the gate instead?

<details><summary>Check your prediction</summary>

Rescaling a single number to sum to one always gives 1, whatever the logits are. A constant has zero gradient, so the task loss would never reach the router.

The Switch Transformer's fix is to skip the rescaling for top-1: the gate is the winner's own softmax probability, here 0.6, so the expert contributes `0.6 * expert_0(x)`.
That gate moves whenever any logit moves, and the router learns through an ordinary softmax derivative. The choice of expert stays discrete; no straight-through estimator is needed.

</details>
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

Write `topk_router(router_logits, top_k)`, which returns a `RouterOutput` with the logits, the full softmax probabilities, the indices of the `top_k` largest logits (largest first), the chosen experts' probabilities (`topk_affinities`), and the gates.
When `top_k > 1`, the gates are the chosen probabilities rescaled to sum to one. When `top_k == 1`, use the gate you settled on in the prediction above. If two logits are equal, the lower expert index wins, so ties give the same answer on every machine.

<details><summary>Expected output</summary>

For probabilities `[0.6, 0.3, 0.1]`: top-1 gate is `0.6`, top-2 gates are
`[2/3, 1/3]`, and the task-loss router gradient is nonzero. Ties resolve to the
lower expert index.

</details>
<details><summary>Hint</summary>

`topk` doesn't promise which of two equal logits comes first. Which sort can be asked to leave equal values in their original order? Once you have the indices, `gather` picks out the probabilities that belong to them.

</details>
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
## Why would a model throw tokens away?

The router chooses freely, so one expert may be asked for by 5 tokens and another by 500. That's awkward for hardware. Each expert's tokens go into a buffer of a fixed size, so that all experts can run as one batched matrix multiply, and in a large model each expert may live on a different device.
How big should the buffers be? Big enough for the worst case means every expert gets room for *all* the tokens, and most of that memory and compute is spent on padding.

So many MoEs fix the size in advance: each expert gets `capacity_factor` times its fair share, `tokens * top_k / n_experts`. A factor of 1.0 leaves no slack, 1.5 leaves half as much again.
A token that arrives when its expert's buffer is full is **dropped**: no expert processes it. (Some newer systems are built to avoid drops altogether, at the price of variable-size batches.)

Real systems usually share the buffers across a whole batch. Ours gives every sequence its own, so that one sequence can't change another's output. Keep the drops in mind: they come back in Part 4.

**Make a prediction first:** One sequence sends three successive tokens to expert 0, which has room for one. Which token is kept, and does it matter if a later token wanted that expert more?

<details><summary>Check your prediction</summary>

The first one is kept, whatever the later tokens want. In a decoder, a later token must not change what an earlier position computes, so slots are handed out left to right and never taken back.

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
left-to-right, dropping assignments once that expert's quota is full.

`topk_indices` has shape `(sequence, top_k)`, or `(batch, sequence, top_k)` with
a separate quota for every row. Tokens where `token_mask` is False request
nothing. `None` or `math.inf` as the factor means nobody is dropped.

`topk_affinities` is an argument because other allocation rules rank by it. Ours
goes by position alone, so you won't use it.

Return a `CapacityState` with these fields:

- `capacity`: slots per expert (the largest over the rows);
- `slot_indices`: the slot each assignment got, `-1` if it was dropped or masked, in the shape of `topk_indices`;
- `keep_mask`: True where a slot was given, same shape;
- `requested_counts` and `kept_counts`: `(n_experts,)` integer tensors, summed over rows;
- `dropped_count` and `dropped_fraction` (of the requested assignments; 0.0 if there were none).

<details><summary>Expected output</summary>

The hand-computed ledger has capacity 2, requested counts `[3,3,2]`, retained
counts `[2,2,2]`, and two drops. Its slots are
`[[0,0],[1,0],[-1,1],[1,-1]]`. Altering a later affinity cannot evict an
already admitted earlier assignment. Empty and masked rows remain valid.

</details>
<details><summary>Hint</summary>

What do you need to remember about each expert while you walk through one sequence, and when do you start again from zero?

</details>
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

**Question - a later token can't push an earlier one out. Can a *longer sequence* still change what an earlier token gets?**

<details><summary>Answer</summary>

Yes, through the size of the buffer. The quota is `ceil(capacity_factor * tokens * top_k / n_experts)`, so it grows with the length, and a token that was dropped in a short sequence may find room when more tokens follow it.
With the length and the mask fixed, it makes no difference to the earlier tokens what the later ones *are*.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now that every token has a slot or has been turned away, we can move the tokens: into the expert buffers, and back to their positions afterwards.

**Make a prediction first:** If capacity drops a token completely, what does the expert layer output at that token's position, and can the token learn anything from the experts?

<details><summary>Check your prediction</summary>

The output there is exactly zero, and no gradient reaches the token through the experts. In a full model the token isn't lost: the residual stream carries it past the expert layer unchanged.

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

Write two functions.

- `dispatch_tokens(token_activations, topk_indices, capacity, n_experts)` copies each kept token into its slot and returns the buffers, shape `(experts, capacity, d_model)`. Unused slots stay zero. `capacity` is the `CapacityState` you just wrote.
- `combine_expert_outputs(expert_outputs, topk_indices, topk_gates, capacity)` multiplies each slot's output by its token's gate and adds it back at the token's position. It returns two tensors: the combined outputs `(sequence, d_model)`, and the sum of the surviving gates for each token `(sequence,)`.

Both must also work with a batch dimension in front, giving `(batch, experts, capacity, d_model)` and `(batch, sequence, d_model)`. If a token loses one of its two experts, don't rescale the gate that's left. Gradients have to reach both the activations and the gates, or neither the experts' input nor the router can learn.

<details><summary>Expected output</summary>

```text
manual combined outputs match exactly
activation gradient norm > 0 and gate gradient norm > 0
All dispatch/combine tests passed!
```

</details>

<details><summary>Hint</summary>

`keep_mask` tells you which assignments have a slot; what does `t.nonzero` make of it? And when both experts of a token kept it, what happens to the first contribution if you *write* the second one to the same position?
`index_add_` is worth a look.

</details>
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

The choice of expert has no gradient, so the router learns through the gate: the winner's own probability for top-1, rescaled probabilities for more.
Expert buffers have a fixed size, so some tokens may find no room. A dropped token gets zeros from the expert layer and has to live on what's in the residual stream already.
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
Tokens now find their way into an expert's buffer and back. Two things are still missing: the experts themselves, and something that keeps a router from sending every token to the same one.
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

We've written `__init__`: `self.experts` is an `nn.ModuleList` with one two-layer GELU MLP per expert. You write `forward`, which applies expert `e` to buffer `e` and to nothing else.
The experts share no weights. That's why an MoE has many more parameters than it uses for any one token.

`dispatched` has shape `(experts, capacity, d_model)`, or `(batch, experts, capacity, d_model)` with a batch in front. Return a tensor of the same shape.

<details><summary>Expected output</summary>

```text
output shape equals input shape
expert parameters have different storage
input gradients are nonzero
```

</details>

<details><summary>Hint</summary>

Which axis of `dispatched` counts the experts when there's no batch, and which one when there is? The output has to have them in the same place.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class ExpertMLPs(nn.Module):
#     def __init__(self, n_experts, d_model, d_expert):
#         super().__init__()
#         self.experts = nn.ModuleList(
#             [
#                 nn.Sequential(nn.Linear(d_model, d_expert), nn.GELU(), nn.Linear(d_expert, d_model))
#                 for _ in range(n_experts)
#             ]
#         )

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
The next exercise adds two losses to the router: one meant to spread the load across the experts, one meant to keep its logits small.

**Make a prediction first:** Which has the larger load-balancing loss, a balanced router or a collapsed one, and which loss changes if you add one constant to every expert logit?

<details><summary>Check your prediction</summary>

The collapsed one. With three experts, and a router that puts nearly all its probability on one of them, it approaches 3; a balanced router gets 1. A constant added to every logit leaves the softmax alone, so the load-balancing loss can't see it. The z-loss does: it looks at their `logsumexp`, which moves with that constant.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 5 - implement the load-balancing loss and z-loss

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 16 minutes on this exercise.
> ```

You'll write two small functions. Here is each one worked by hand.

**1. Load balancing.** For each expert take its *importance* (its mean router probability over tokens) and its *load* (its share of all the choices made; with top-k routing every token makes `top_k` of them), multiply, sum over experts, and multiply by the number of experts. Four tokens and two experts:

| token | probabilities | chosen expert |
|---|---|---|
| 0 | 0.7, 0.3 | 0 |
| 1 | 0.7, 0.3 | 0 |
| 2 | 0.6, 0.4 | 0 |
| 3 | 0.4, 0.6 | 1 |

Importance is `[0.6, 0.4]`, load is `[0.75, 0.25]`, and the loss is `2 * (0.6 * 0.75 + 0.4 * 0.25) = 1.1`.
Choices can't be differentiated, so load is treated as a constant (`.detach()`): it says *which* experts are too busy, and the gradient flows through importance, lowering the probability of exactly those.

**2. z-loss.** For each token compute `logsumexp(logits)`, square it, and then average over tokens. For two tokens with logits `[1, 0]` and `[0, 0]`: `logsumexp` gives 1.313 and 0.693, the squares are 1.724 and 0.480,
and the loss is 1.102. It pulls each token's `logsumexp` towards 0. That number roughly follows the *largest* logit, so the z-loss doesn't bound every single one: for `[0, -100, -100]` it's zero.

Both functions also take an optional `token_mask`; average over the tokens where it's true.

<details><summary>Expected output</summary>

```text
balanced aux loss = 1; collapsed aux loss > 2.8
aux gradient lowers the overloaded expert and raises unused experts
common +10 logit shift strongly increases z-loss
one z-loss gradient step lowers log-partition RMS without changing a uniform softmax
```

</details>

<details><summary>Hint</summary>

For the load you have to count how often each expert was chosen. What shape does `F.one_hot` give `topk_indices`, and which of those axes do you average away, so that the loads of all experts add up to 1?

</details>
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

# HIDE
if MAIN:
    tests.test_router_losses_have_semantic_controls(load_balancing_loss, router_z_loss)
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
You now have every part of the layer. The next exercise puts them together.

**Make a prediction first:** Two six-token sequences send every token to expert 0, out of three experts, and `capacity_factor` is 1. How many tokens does that expert keep, and what fraction of all tokens is dropped?

<details><summary>Check your prediction</summary>

Each sequence gives each expert `ceil(1.0 * 6 / 3) = 2` slots, so expert 0 keeps 2 tokens per sequence, 4 in all. The other 8 of 12 are dropped: 67%, although two thirds of the slots are empty.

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
> You should spend up to 25 minutes on this exercise.
> ```

We've written `__init__`. It holds `self.router`, a linear layer from `d_model` to `n_experts`, and your `ExpertMLPs` as `self.expert_mlps`.
It also sets the router's bias to zero except for expert 0, which starts at `config.router_bias_init`. A large value makes a fresh router prefer expert 0, which is how we'll start routers off badly in Part 4.

You write `forward`. `hidden` has shape `(batch, sequence, d_model)`:

1. compute the router's logits for every token and pass them, flattened to `(batch * sequence, n_experts)`, to your `topk_router`;
2. reshape its indices and the chosen experts' probabilities (`topk_affinities`) back to `(batch, sequence, top_k)` and call `compute_capacity_state`, with `token_mask` and the capacity factor. Careful: here `capacity_factor=None` means "use `config.capacity_factor`", while in Exercise 2 `None` meant "nobody is dropped". Ask for no drops with `math.inf`;
3. dispatch, run the experts, set the output buffers of every expert in `ablate_experts` to zero, and combine;
4. return a `MoEForwardOutput(output, router, capacity, combined_weight, load_balancing_loss, router_z_loss)`. `router` is a `RouterOutput` with every field reshaped to `(batch, sequence, ...)`. Compute both losses over the tokens where `token_mask` is True.

<details><summary>Expected output</summary>

```text
unbounded top-2 output matches a token-by-token oracle
finite biased top-1 exposes dropped tokens
top-1 task path gives nonzero router-weight gradients
```

</details>

<details><summary>Hint</summary>

Your router returns two numbers for every chosen expert, an affinity and a gate. Which one multiplies the expert's output, and which one belongs to the ledger?

</details>

After the tests, the code cell runs the example from the prediction above and prints its ledger: the chosen experts, how many tokens each expert was asked to take and how many it kept, the drops, and the combined weight of every token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class SparseMoE(nn.Module):
#     def __init__(self, config: MoEConfig):
#         super().__init__()
#         self.config = config
#         self.router = nn.Linear(config.d_model, config.n_experts)
#         self.expert_mlps = ExpertMLPs(config.n_experts, config.d_model, config.d_expert)
#         with t.no_grad():
#             self.router.bias.zero_()
#             self.router.bias[0] = config.router_bias_init

#     def forward(
#         self,
#         hidden,
#         *,
#         token_mask=None,
#         capacity_factor=None,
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
        ablate_experts: Iterable[int] = (),
    ) -> MoEForwardOutput:
        batch, sequence, d_model = hidden.shape
        flat_hidden = hidden.reshape(batch * sequence, d_model)
        flat_mask = None if token_mask is None else token_mask.reshape(-1).bool()
        logits = self.router(flat_hidden)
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
    tests.test_sparse_moe_ignores_masked_tokens(SparseMoE)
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

**Question - look at `combined_weight`. Which tokens did the full expert turn away, and what does the layer output for them?**

<details><summary>Answer</summary>

The first two tokens of each sequence have a combined weight of 1: they got a slot, and the router was almost certain of its choice. The other four have 0. They came too late, so the layer's output for them is exactly zero, while experts 1 and 2 have two empty slots each.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

You have a working sparse layer: route, find room, dispatch, compute, combine. A brute-force loop over tokens gives the same outputs, and overflow shows up in the ledger instead of disappearing.
The two router losses do different jobs. The load-balancing loss sees which experts are busy and can't see a shift of all logits; the z-loss sees only their `logsumexp`, which roughly follows the largest logit.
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
The layer works on its own. To find out what its experts are *for*, we need three more things: a model around it, a task whose every answer we know, and a way to measure what the model loses without an expert.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 7 - build the decoder: a block, and the model that stacks it

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Two classes, and we've written both `__init__`s. You write the two `forward`s.

**`MoETransformerBlock.forward(hidden, ...)`.** The block holds `self.attention_norm`, `self.attention` (the supplied `CausalSelfAttention`), `self.moe_norm` and `self.moe` (your `SparseMoE`).

- Attention reads the normalised input, and its output is added to `hidden`. `self.attention(x)` returns a pair: the output, and a key-value cache that only the Bonus uses.
- The MoE reads the normalised *result*, and its `.output` is added on top. Pass `token_mask`, `capacity_factor` and `ablate_experts` on to it.
- Return two things: the new hidden states and the MoE's whole `MoEForwardOutput`.

**`SparseMoETransformer.forward(input_ids, ...)`.** The model holds the embeddings, `self.blocks`, a final LayerNorm, and an unembedding that shares its weights with the token embedding.

- Add the token embeddings and the position embeddings of positions 0, 1, 2, ...
- Run the blocks one after another, passing the other arguments on. `moe_token_mask` is what the blocks call `token_mask`.
- Return `ModelOutput(logits, moe_outputs)`: the logits after the final norm and the unembedding, and a tuple with every block's `MoEForwardOutput`.

The positions are a fixed table of sines and cosines, `sinusoidal_position_table`, and they aren't trained. Keep it that way: Part 4's numbers depend on it.
With *learned* position embeddings the main effects there keep their direction but come out weaker. One possible reason is that the fixed table makes it easy for attention to find "the token before this one" from the first step on.

<details><summary>Hint - the block</summary>

Which tensor does each of the two layer norms read? And who adds the residual, the block or your `SparseMoE`?

</details>

<details><summary>Hint - the model</summary>

`self.position_embedding` is an ordinary embedding: it wants integers. Which integers are the positions of a sequence, and on which device do they have to be? Do you need a batch axis, or does broadcasting take care of it?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class MoETransformerBlock(nn.Module):
#     def __init__(self, config: MoEConfig):
#         super().__init__()
#         self.attention_norm = nn.LayerNorm(config.d_model)
#         self.attention = CausalSelfAttention(config)
#         self.moe_norm = nn.LayerNorm(config.d_model)
#         self.moe = SparseMoE(config)

#     def forward(self, hidden, *, token_mask=None, capacity_factor=None, ablate_experts=()):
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
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> tuple[t.Tensor, MoEForwardOutput]:
        attention_output, _ = self.attention(self.attention_norm(hidden))
        hidden = hidden + attention_output
        moe_output = self.moe(
            self.moe_norm(hidden),
            token_mask=token_mask,
            capacity_factor=capacity_factor,
            ablate_experts=ablate_experts,
        )
        return hidden + moe_output.output, moe_output
# END SOLUTION


# EXERCISE
# class SparseMoETransformer(nn.Module):
#     def __init__(self, config: MoEConfig):
#         super().__init__()
#         self.config = config
#         self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
#         self.position_embedding = nn.Embedding.from_pretrained(
#             sinusoidal_position_table(config.max_seq_len, config.d_model), freeze=True
#         )
#         self.blocks = nn.ModuleList([MoETransformerBlock(config) for _ in range(config.n_layers)])
#         self.final_norm = nn.LayerNorm(config.d_model)
#         self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
#         self.lm_head.weight = self.token_embedding.weight

#     def forward(self, input_ids, *, capacity_factor=None, ablate_experts=(), moe_token_mask=None):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class SparseMoETransformer(nn.Module):
    """A decoder-only transformer whose FFNs are sparse MoE layers."""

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
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
        moe_token_mask: t.Tensor | None = None,
    ) -> ModelOutput:
        positions = t.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        moe_outputs = []
        for block in self.blocks:
            hidden, moe_output = block(
                hidden, token_mask=moe_token_mask, capacity_factor=capacity_factor, ablate_experts=ablate_experts
            )
            moe_outputs.append(moe_output)
        return ModelOutput(self.lm_head(self.final_norm(hidden)), tuple(moe_outputs))
# END SOLUTION

# HIDE
if MAIN:
    tests.test_moe_transformer_block_shapes(MoETransformerBlock)
    tests.test_causal_attention_has_no_future_leakage(CausalSelfAttention)
    tests.test_complete_model_uses_positions_and_passes_every_argument(SparseMoETransformer)
    tests.test_finite_capacity_decoder_has_prefix_and_batch_invariance(SparseMoETransformer)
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

**Question - an operation token arrives at a full expert and is dropped. What can still reach the logits at its position?**

<details><summary>Answer</summary>

Its own embedding, and whatever attention added to it: both travel along the residual stream, past the experts. So there are two ways through this block, one through an expert and one around it. Keep both in mind for Part 4.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 8 - construct the mixed-operation language task

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 22 minutes on this exercise.
> ```

Generate `BOS, value, operation, next_value, ...` streams where operations can change at every transition. Grade only predictions after operation tokens.

Every token is an integer. `BOS_TOKEN` is 0. Operation `k` is the token `REGIME_TOKEN_OFFSET + k`, so 1, 2 and 3, and the value `v` is the token `DATA_TOKEN_OFFSET + v`, so 4 to 8.
The code calls an operation a "regime": 0 is copy, 1 is successor (add one) and 2 is predecessor (subtract one). Values wrap around modulo 5, so the successor of 4 is 0.

- `regime_transition(regime, value, modulus)` returns the next value for every element of two integer tensors of the same shape. These are plain numbers, not tokens.
- `make_regime_sequences(regimes, starts, n_data_tokens, modulus)` returns the token sequences, of shape `(batch, 2 * n_data_tokens)`. `starts` has shape `(batch,)` and holds each row's first value.
  `regimes` has shape `(batch, n_data_tokens - 1)`, one operation per transition, **or** shape `(batch,)`, in which case a row uses its one operation throughout.
- `next_token_loss(logits, sequences)` returns the mean cross-entropy, a scalar. `logits` come from the model run on `sequences[:, :-1]`; average only over the positions where that input is an operation token.

For example, operations `[0, 1, 2, 1]` from start value 2 give the values 2, 2, 3, 2, 3 and the tokens `[0, 6, 1, 6, 2, 7, 3, 6, 2, 7]`.

<details><summary>Expected output</summary>

```text
copy/successor/predecessor exact examples match
perfect operation-position logits give loss < 1e-6
```

</details>

<details><summary>Hint</summary>

If `regimes` has shape `(batch,)`, turn it into one column per transition first; then there's only one case left. In the finished row, which positions hold operations and which hold values?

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
## Train it once

You have a model and a task, so let's see whether they work together. The cell below trains your model once, for 180 steps, in a few seconds on one CPU core.
The loss is your task loss plus 0.2 times your load-balancing loss, and only the operation tokens go to the experts. The streams it's tested on don't occur in training.

**Make a prediction first:** how many of the answers does the untrained model get right, and how many after 180 steps? (Guessing among all 15 tokens gets 7%, guessing among the five values 20%.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    t.manual_seed(0)
    first_model = SparseMoETransformer(MoEConfig()).to(device)
    first_config = TrainingConfig(steps=180, seed=0)
    first_streams = build_disjoint_mixed_streams(first_config, seed=0, device=device, make_sequences=make_regime_sequences)
    optimizer = t.optim.AdamW(first_model.parameters(), lr=first_config.learning_rate)

    def operation_mask(inputs: t.Tensor) -> t.Tensor:
        return inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)

    def show_answers(title: str) -> None:
        new_streams = first_streams.dev_sequences
        inputs = new_streams[:, :-1]
        with t.inference_mode():
            logits = first_model(inputs, moe_token_mask=operation_mask(inputs)).logits
        answers = (logits[0].argmax(dim=-1) - DATA_TOKEN_OFFSET)[operation_mask(inputs)[0]].tolist()
        shown = "".join(f"{answer if answer >= 0 else 'op':>6}" for answer in answers)  # "op": an operation token, not a value
        print(f"{title:>16}{shown}   {next_token_accuracy(logits, new_streams):.1%} right on all new streams")

    example_stream = first_streams.dev_sequences[0].tolist()
    print(f"one new stream, start value {example_stream[1] - DATA_TOKEN_OFFSET}")
    print(f"{'operation':>16}" + "".join(f"{REGIME_NAMES[token - REGIME_TOKEN_OFFSET][:4]:>6}" for token in example_stream[2::2]))
    print(f"{'right answer':>16}" + "".join(f"{token - DATA_TOKEN_OFFSET:>6}" for token in example_stream[3::2]))
    show_answers("before training")
    for sequences in first_streams.train_batches:
        inputs = sequences[:, :-1]
        output = first_model(inputs, moe_token_mask=operation_mask(inputs))
        loss = next_token_loss(output.logits, sequences) + 0.2 * output.moe_outputs[0].load_balancing_loss
        optimizer.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(first_model.parameters(), 1.0)
        optimizer.step()
    show_answers("after training")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">one new stream, start value 3
       operation  copy  pred  succ  succ  copy  succ  copy  succ
    right answer     3     2     3     4     4     0     0     1
 before training    op    op    op    op    op    op    op    op   0.0% right on all new streams
  after training     3     2     3     4     4     0     0     1   99.7% right on all new streams</pre>

</details>

**Question - why does the untrained model do worse than a random guess? What does the trained one have to bring together at an operation token? And what does its accuracy not tell you?**

<details><summary>Answer</summary>

The untrained model gets nothing right, not even the 7% of a random guess, because it isn't random: the unembedding shares its weights with the embedding, so a fresh model predicts the token it has just read. At an operation token that's the operation, never the answer.

The trained model needs the operation, which is the token itself, and the value just before it, which only attention can fetch. Then something has to turn the two into the next value, wrapping around at both ends.

The accuracy says that some part of the model does that. It doesn't say which part, or whether the experts have anything to do with it. For that you need another measurement, and it's the next thing you'll write.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 9 - measure what removing each expert costs

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Routing will tell you where tokens *go*. To find out whether an expert is *needed*, remove it and measure the damage. You'll write the measurement we use for the rest of the lesson in two steps.

- `next_token_loss_by_regime(logits, sequences)` returns a `(3,)` tensor: the mean cross-entropy of the predictions made at copy, successor and predecessor tokens.
- `expert_ablation_loss_map(model, sequences, capacity_factor=None)` returns an `AblationLossMap` with `intact_loss` (that `(3,)` vector for the intact model) and `loss_change`, a `(3, n_experts)` tensor whose entry `[k, e]` is operation `k`'s loss with expert `e` removed (`ablate_experts=(e,)`) minus its intact loss.

Measure everything at **one** capacity: `capacity_factor=None` means the model's own `model.config.capacity_factor`, the setting its accuracy is reported at.
In this lesson only the operation tokens go to the experts: that's where the answer is due, and other tokens would take up their room. So always pass `moe_token_mask`, a mask that is True exactly where the input token is an operation (`REGIME_TOKEN_OFFSET` up to, but not including, `DATA_TOKEN_OFFSET`).
We use loss rather than accuracy because a model can keep its argmax while losing most of its confidence, and loss sees that.

<details><summary>Hint</summary>

`F.cross_entropy` averages over everything unless you ask for one loss per position (see its `reduction` argument), and it wants the class axis second. With a loss for every position, which ones do you average for operation `k`?
And how many times does the model have to run for the whole map?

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
**Question - what must `loss_change[copy, 2]` be, and where can damage land at all?**

<details><summary>Answer</summary>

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

You composed blocks into a small decoder, built mixed-operation streams in which every answer is known, and saw that the one learns the other within seconds.
And you wrote the measurement the rest of the lesson leans on: the loss change, per operation, when one expert is removed, at the model's own capacity.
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

The experiments need a few pieces that are not the point of the lesson: unique mixed train, dev and final streams, an equal-width dense baseline, accuracy and entropy helpers and the plotting code.
They live in `utils.py`, and wherever they need something you built (your `make_regime_sequences`, your `SparseMoETransformer`, your `next_token_loss`) you hand it to them as an argument. Everything that trains or measures a model is on this page.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    tests.test_disjoint_streams_are_unique_and_genuinely_mixed()
if MAIN:
    tests.test_factorial_models_clone_identical_sparse_initialization_and_align_dense()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The training loop

Every model in this part is trained by the loop below: the short one from Part 3 with a z-loss and bookkeeping added, on identical ordered batches for a given seed. Locate the task loss, aux loss, z-loss, `zero_grad`, `backward` and optimizer step before moving on. Training and every evaluation use the model's own `capacity_factor`.
The last four arguments are for experiments later in this part; leave them for now.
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
    loss_fn=None,  # a task loss (logits, sequences, kept) to use instead of next_token_loss
    offline_experts: Iterable[int] = (),  # experts that return zeros during training
    probe=None,  # called as probe(step) every `probe_every` steps
    probe_every: int = 10,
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
    training_requests = training_drops = 0
    for step in range(1, config.steps + 1):
        sequences = train_batches[step - 1]
        inputs = sequences[:, :-1]
        moe_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
        output = model(
            inputs,
            capacity_factor=model.config.capacity_factor,
            ablate_experts=offline_experts,
            moe_token_mask=moe_mask,
        )
        for item in output.moe_outputs:
            training_requests += int(item.capacity.requested_counts.sum())
            training_drops += item.capacity.dropped_count
        if loss_fn is None:
            language_loss = next_token_loss(output.logits, sequences)
        else:
            kept = output.moe_outputs[-1].capacity.keep_mask.any(dim=-1)  # the tokens an expert had room for
            language_loss = loss_fn(output.logits, sequences, kept)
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
        if probe is not None and step % probe_every == 0:
            model.eval()
            probe(step)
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
        training_drops / max(training_requests, 1),
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four ways to train a router

For each of three seeds, one initialization is copied into four conditions: load-balancing loss and z-loss (`aux+z`), each alone, or `neither`.
The router's bias starts at 4 for expert 0 (`MoEConfig().router_bias_init`), so a router with nothing pushing back can collapse. A dense model with one FFN of the same width shares the initialization and the batches.
All models train for 180 steps at `capacity_factor=1.0`, and are measured at that same capacity on held-out final data.

For each sparse model we record accuracy, the load entropy of the router's choices (1 when all experts are asked for equally often, 0 when one is asked for everything), the fraction of tokens dropped for lack of room, and one causal number: the loss change when every token loses its own expert.
That number comes from your `expert_ablation_loss_map`: summing `loss_change` over experts gives, for each operation, the average loss change of a token whose own expert is removed.
Two details of that number: it's averaged over the three operations with equal weight, and it includes tokens that were already dropped. Those had no expert to lose, so they pull it down.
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


def run_factorial_experiment(seeds: Sequence[int] = (7, 19, 31), steps: int = 180) -> dict:
    """Train the four aux/z conditions and the dense control per seed, and measure them at one capacity."""

    rows, balanced, favourite_shares = [], [], []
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
            if name == "aux+z":  # each operation's favourite expert: what share of its tokens does it get?
                favourite_shares.append((seed, routing_by_regime(model, streams.dev_sequences).max(dim=1).values.tolist()))
            if seed == seeds[0] and name == "aux+z":
                example = {
                    "dev_routing": routing_by_regime(model, streams.dev_sequences),
                    "intact_loss": ablation.intact_loss,
                    "loss_change": ablation.loss_change,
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
        balanced.append((seed, sparse_models["aux+z"], streams))  # kept for the Bonus
    return {"rows": rows, "balanced": balanced, "example": example, "favourite_shares": favourite_shares}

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
    print("aux+z, seed 7, dev routing by operation (rows copy/successor/predecessor, columns experts):\n", factorial["example"]["dev_routing"])
    print("aux+z, seed 7, loss change on final data when each expert (column) is removed:\n", factorial["example"]["loss_change"])
    copy_loss, copy_change = (float(factorial["example"][key][index]) for key, index in (("intact_loss", 0), ("loss_change", (0, 0))))
    print(f"removing expert 0 from that model raises the copy loss by {copy_change:+.4f} nats: the right answer keeps {math.exp(-copy_change):.1%} "
          f"of its probability,\n  {math.exp(-copy_loss):.3f} with all experts and {math.exp(-copy_loss - copy_change):.3f} without expert 0 (geometric mean over the copy tokens)")
    for seed, shares in factorial["favourite_shares"]:
        print(f"aux+z, seed {seed}: share of copy/successor/predecessor tokens at that operation's favourite expert {[round(v, 2) for v in shares]}")
    conditions_figure = plot_four_conditions(
        factorial["rows"], root_dir / chapter / "exercises" / section / "media" / "four_conditions.png"
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/four_conditions.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - what can accuracy tell you about these five models? And what does a copy token lose in the tidy run from the introduction when expert 0 is gone?**

<details><summary>Answer</summary>

- **Panel A:** all five models get 0.99 to 1.00 of the final data right. (The chance line here is 1/15, a guess among all 15 tokens. Later figures use 0.2, a guess among the five values, which is what a model does once it knows that a value comes next.) The collapsed `neither` router (0.997 on average) does as well as the balanced `aux+z` one (0.994).
- **Panel B:** the routing is not alike at all. With a load-balancing loss the router's choices are spread evenly (load entropy 0.998 to 0.999). With neither loss every token goes to one expert (0.000) and 62.5% of the tokens are dropped for lack of room.
  `z-only` lands in between (0.353 on average) and varies from seed to seed.
- **Panel C:** taking each token's own expert away costs it 0.04 to 0.09 nats on average, in every condition.
  Here is the answer to the question this lesson opened with: in the seed-7 run the balanced router sends 89% of the copy tokens to expert 0. Take expert 0 away, and the right answer at a copy token keeps 93% of its probability:
  0.989 with all experts, 0.919 without expert 0, where a guess among the five values would give 0.2.
  (Those are geometric means over the copy tokens. In nats, the copy loss rises by 0.074; all of this is printed above.)
  That run splits the operations unusually neatly. In the other two seeds the favourite expert of an operation gets between 38% and 85% of its tokens, and the damage is just as small.
  The dashed line at 1.61 nats (the log of 5) is what a perfect model would lose if it fell back to guessing among the five values. No condition comes close to it.

So accuracy can't tell a collapsed router from a balanced one, and a clean-looking route didn't make its expert necessary. The next section asks why.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does a routing map tell you about an ablation map?

Panel C is the puzzle: a balanced router, and hardly any damage when a token loses its expert. Two stories fit. Either the learned split was too messy for any expert to matter, or something other than the experts is answering.

There is a candidate for that something. The answer at an operation token needs the previous value, and attention is what brings it there.
But attention could do more than fetch: with one head per operation, each head's OV circuit could map the value it reads straight to `value`, `value + 1` or `value - 1` and write the answer into the residual stream. Call that the **attention road**.

We'll look at both stories with a matched 2 x 2 experiment. One factor is the router:
**learned** (trained from a random start, as before) or **planted** (set by hand to send copy to expert 0, successor to expert 1 and predecessor to expert 2, then frozen; what attention adds to its input can still tip a few tokens elsewhere).
The other is the road: **open** (the block you built) or **closed** (a block whose attention output goes only into the experts' input, never into the residual stream).
All four models start from the same initialization, see the same batches, train with the same loss (load balancing on; z-loss off, because a planted router's logits are large on purpose and z-loss would fight them) and are measured at the same capacity.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 10 - close the attention road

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

In your open block, which tensor do you add the experts' output to, and what is already in it by then?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class ClosedRoadBlock(MoETransformerBlock):
#     def forward(self, hidden, *, token_mask=None, capacity_factor=None, ablate_experts=()):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class ClosedRoadBlock(MoETransformerBlock):
    """Attention informs the experts but never writes to the residual stream."""

    def forward(
        self,
        hidden: t.Tensor,
        *,
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> tuple[t.Tensor, MoEForwardOutput]:
        attention_output, _ = self.attention(self.attention_norm(hidden))
        moe_output = self.moe(
            self.moe_norm(hidden + attention_output),
            token_mask=token_mask,
            capacity_factor=capacity_factor,
            ablate_experts=ablate_experts,
        )
        return hidden + moe_output.output, moe_output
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
### Exercise 11 - plant a router that sends each operation to its own expert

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

<details><summary>Hint - an operation goes to the wrong expert</summary>

Which embedding dimension do you write for operation `k`, and which column of the router do you read? Both have to be the same entry of `PLANTED_OPERATION_DIMS`.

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

`build_road_model` makes one of the four models, untrained, with its data, and `train_road_condition` trains it.
Both routers get the same planted operation-token embeddings, so the learned and planted models differ only in the router's weights; the closed models differ from the open ones only in the block's wiring (`use_block_class` swaps in your `ClosedRoadBlock` and keeps every weight).
`measure_road_model` then records, with your functions:

- **routing**: the fraction of each operation's tokens the router sends to each expert, on dev data;
- **ablation**: your `expert_ablation_loss_map` on the final data, and from it the loss change when each token loses its own expert;
- **the control**: accuracy with every expert removed, which says how much of the task the attention road can do alone;
- the fraction of operation tokens dropped for lack of room, on the final data;
- **the rank check**: for how many of the three operations the busiest expert is also the most damaging one to remove.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def build_road_model(
    seed: int, *, routing: str, road: str, capacity_factor: float = 1.0, steps: int = 180
) -> tuple[SparseMoETransformer, MixedSequenceStreams]:
    """An untrained cell of the 2 x 2, and its data: a learned or planted router, behind an open or closed attention road."""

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
    return model.to(device), streams


def train_road_condition(
    seed: int,
    *,
    routing: str,
    road: str,
    capacity_factor: float = 1.0,
    steps: int = 180,
    aux_coefficient: float = 0.2,
) -> tuple[SparseMoETransformer, MixedSequenceStreams]:
    """Build one cell of the 2 x 2 and train it."""

    model, streams = build_road_model(seed, routing=routing, road=road, capacity_factor=capacity_factor, steps=steps)
    trace = train_sparse_model(
        model,
        TrainingConfig(steps=steps, seed=seed),
        aux_coefficient=aux_coefficient,
        z_coefficient=0.0,
        device=device,
        train_batches=streams.train_batches,
        dev_sequences=streams.dev_sequences,
    )
    model.training_dropped_fraction = trace.training_dropped_fraction
    return model, streams


def measure_road_model(
    model: SparseMoETransformer, streams: MixedSequenceStreams, capacity_factor: float | None = None
) -> dict:
    """Routing on dev data; ablation, accuracy and the no-expert control on final data, at one capacity (the model's)."""

    capacity = model.config.capacity_factor if capacity_factor is None else capacity_factor
    ablation = expert_ablation_loss_map(model, streams.final_test_sequences, capacity_factor=capacity)
    routing = routing_by_regime(model, streams.dev_sequences)
    accuracy, moe_output = evaluate_sparse(model, streams.final_test_sequences, capacity_factor=capacity)
    no_expert_accuracy, _ = evaluate_sparse(
        model, streams.final_test_sequences, capacity_factor=capacity, ablate_experts=range(model.config.n_experts)
    )
    return {
        "routing": routing,
        "loss_change": ablation.loss_change,
        "busiest_is_most_damaging": int(routing.argmax(dim=1).eq(ablation.loss_change.argmax(dim=1)).sum()),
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
**Make a prediction first:** no learned router split the operations as cleanly as the planted one does. Behind the **open** road, how much does a planted copy token lose when expert 0 goes: under 0.5 nats, 0.5 to 2, or more than 2? (Guessing among the five values costs 1.6.)
And what accuracy does that model keep if *every* expert is removed?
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
            f"dropped {[round(r['dropped_fraction'], 3) for r in runs]}, "
            f"busiest expert is the most damaging: {sum(r['busiest_is_most_damaging'] for r in runs)}/9"
        )
    for routing in ("learned", "planted"):
        paired = [
            closed["own_expert_loss_change"] - opened["own_expert_loss_change"]
            for opened, closed in zip(road_results[(routing, "open")], road_results[(routing, "closed")])
        ]
        print(f"{routing} router, closed minus open, same seed: {[round(d, 3) for d in paired]}")
    for (routing, road), runs in road_results.items():
        print(f"{routing}/{road}, seed 7 routing:\n{runs[0]['routing']}\nloss change:\n{runs[0]['loss_change']}")
    road_figure = plot_routing_and_damage(
        road_results, root_dir / chapter / "exercises" / section / "media" / "routing_and_damage.png"
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/routing_and_damage.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - two stories were left: the learned split was too messy, or something other than the experts answers. Which one survives? And which of these numbers was fixed before we trained anything?**

<details><summary>Answer</summary>

The heatmaps are the planted router at seed 7; the panel on the right has all four kinds of model and every seed.

- **Open road.** The planted router sends nearly every token to its own operation's expert (0.95 to 1.00 on the diagonal of the blue map), and the red map beside it is nearly blank: removing the copy expert raises the copy loss by 0.078 nats.
  Over three seeds, a token that loses its own expert pays 0.07 to 0.34 nats behind a planted router and 0.02 to 0.08 behind a learned one. So a messy split wasn't the reason.
  With *every* expert removed, the open models still get 0.88 to 1.00 of the answers right. Attention answers on its own, and the experts are a spare road.
- **Paired by seed,** closing the road raises the own-expert loss change by 1.86 to 2.07 nats for the learned router and by 2.17 to 2.68 for the planted one.

**What was fixed in advance?** Only one thing. Behind a closed road, nothing about the previous value can reach the logits once every expert is gone, so accuracy *has* to fall to guessing. It does: 0.16 to 0.22.

How much a token loses with its *own* expert wasn't fixed, not even there: the model first had to learn the task through its experts. It did (0.79 to 0.90 right; a dropped token has nothing left to answer it), and losing the own expert costs 1.9 to 3.0 nats.
So the ablation finds a large effect where there is one, and that's why the small numbers on the open road mean something.

**Does the busiest expert do the most damage?** For the planted router it does in 9 of 9 cases, with the road open or closed. That sounds like more than it is.
Exercise 9 showed that damage can only land on the tokens an expert gets. If every one of those tokens lost the same amount, the busiest expert would always come first, simply because it has the most tokens. (Picking at random would be right in 3 of 9.)
The learned router, which splits an operation over several experts, makes it 9 of 9 with the road open and 6 of 9 with it closed. So the damage per token isn't always even.

So the routing map says **which** expert an operation uses, and it can't say **how much** the model needs it. The same clean blue diagonal goes with 0.08 nats or with more than 2.

But the open road is only wiring. It says attention *may* answer, not that it has to. What made these models use it?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Signature: switch the capacity halfway

Every model so far trained at `capacity_factor=1.0`, where about 12% of the planted router's tokens find their expert full and are dropped. Does that matter for what the model learns?

Comparing two separately trained models would answer it. Changing the setting *in the middle of one run* shows more, because you can watch the same weights before and after:

- **Steps 1 to 180:** planted router, open road, unlimited capacity. No token is ever dropped.
- **Steps 181 to 360:** the same model, the same batches again, but `capacity_factor=1.0`.

Every 10 steps we'll measure three things, always at *unlimited* capacity, so that no token is dropped in the measurement itself: the model's accuracy, the share of tokens the router sends to their planted expert, and the accuracy with every expert removed.

`build_road_model` from above makes the untrained model and its data. `train_stage` trains it for 180 steps at a capacity you choose and returns the measurements as a list of rows. It calls a function you'll write in a moment.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_stage(
    model: SparseMoETransformer,
    streams: MixedSequenceStreams,
    seed: int,
    *,
    capacity_factor: float,
    start_step: int = 0,
    steps: int = 180,
    probe_every: int = 10,
    loss_fn=None,
    offline_experts: Iterable[int] = (),
) -> list[dict]:
    """Train on the first `steps` batches at one capacity (with a fresh optimizer); return a row every `probe_every` steps."""

    model.config = replace(model.config, capacity_factor=capacity_factor)
    rows = []

    def probe(step: int) -> None:
        rows.append({
            "step": start_step + step,
            "accuracy": evaluate_sparse(model, streams.final_test_sequences, capacity_factor=math.inf)[0],
            "no_expert_accuracy": accuracy_without_experts(model, streams.final_test_sequences),
            "planted_share": float(routing_by_regime(model, streams.dev_sequences).diagonal().mean()),
        })

    if start_step == 0:
        probe(0)
    train_sparse_model(
        model,
        TrainingConfig(steps=steps, seed=seed),
        aux_coefficient=0.2,
        z_coefficient=0.0,
        device=device,
        train_batches=streams.train_batches[:steps],
        dev_sequences=streams.dev_sequences,
        loss_fn=loss_fn,
        offline_experts=offline_experts,
        probe=probe,
        probe_every=probe_every,
    )
    return rows

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** sketch three lines from step 0 to step 360: the intact model's accuracy, the share of tokens sent to their planted expert, and the accuracy with every expert removed (guessing gets 0.2). Which of them move at step 180, in which direction, and how many steps does it take?
And what must the third line do in the control, a model that trains on for 180 more steps *without* the switch, if the switch is what matters?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 12 - switch the capacity, and run the control

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Write three functions.

- `accuracy_without_experts(model, sequences)`: the accuracy on `sequences` when **all** experts are removed in one forward pass, at unlimited capacity. Pass the operation positions as `moe_token_mask`, as you did in Exercise 9, and score with `next_token_accuracy(logits, sequences)`.
- `run_capacity_switch(seed, second_stages, steps=180, probe_every=10)`: build a planted, open-road model with `capacity_factor=math.inf` and train its first stage. Then, for each entry of `second_stages`, train a second stage **from the same step-180 weights**.
  `second_stages` maps a name to the arguments `train_stage` should get, such as `{"capacity_factor": 1.0}`. Return a dictionary from each name to its rows, first stage included.
- `plot_capacity_switch(runs, ax)`: `runs` is a list with one result of `run_capacity_switch` per seed. Draw the first condition's accuracy and planted share (mean over seeds), and the no-expert accuracy of *every* condition: a thin line for each seed and a thick one for the mean. Mark step 180 and the guessing level.

Below them, fill in `SECOND_STAGES` with the switch and its control. The control does everything the switch does except switch, so it also gets a fresh optimizer and sees the same batches a second time.

<details><summary>Hint - my two conditions affect each other</summary>

Training changes a model in place. Which weights does your second condition start from, then, and which should it start from?

</details>

<details><summary>Hint - how do I number the steps?</summary>

`train_stage` has an argument for where to start counting. The step-180 row belongs to the first stage, and all conditions share it.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

COLORS = {"switch to 1.0": "#d1495b", "control: stays unlimited": "#8a8f98"}


# EXERCISE
# def accuracy_without_experts(model, sequences) -> float:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def accuracy_without_experts(model: SparseMoETransformer, sequences: t.Tensor) -> float:
    """Accuracy with every expert's output removed, at unlimited capacity."""

    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    every_expert = tuple(range(model.config.n_experts))
    logits = model(inputs, capacity_factor=math.inf, ablate_experts=every_expert, moe_token_mask=mask).logits
    return next_token_accuracy(logits, sequences)
# END SOLUTION


# EXERCISE
# def run_capacity_switch(seed, second_stages, steps=180, probe_every=10) -> dict[str, list[dict]]:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def run_capacity_switch(
    seed: int, second_stages: dict[str, dict], steps: int = 180, probe_every: int = 10
) -> dict[str, list[dict]]:
    """One first stage at unlimited capacity, then one second stage per condition, each from the same weights."""

    model, streams = build_road_model(seed, routing="planted", road="open", capacity_factor=math.inf, steps=steps)
    first = train_stage(model, streams, seed, capacity_factor=math.inf, steps=steps, probe_every=probe_every)
    runs = {}
    for name, stage in second_stages.items():
        branch = copy.deepcopy(model)
        runs[name] = first + train_stage(
            branch, streams, seed, start_step=steps, steps=steps, probe_every=probe_every, **stage
        )
    return runs
# END SOLUTION


# EXERCISE
# def plot_capacity_switch(runs, ax):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def plot_capacity_switch(runs: list[dict[str, list[dict]]], ax) -> None:
    """The intact model, its routing, and (per seed and on average) what each condition can do without experts."""

    conditions = list(runs[0])
    steps = [row["step"] for row in runs[0][conditions[0]]]

    def curves(name, key):
        return np.array([[row[key] for row in run[name]] for run in runs])  # (seeds, probes)

    ax.plot(steps, curves(conditions[0], "accuracy").mean(0), color="#222222", linewidth=2.5, label="intact model")
    ax.plot(steps, curves(conditions[0], "planted_share").mean(0), color="#4C78A8", linewidth=2, linestyle=":",
            label="routing: share of tokens sent to their planted expert")
    for name in reversed(conditions):  # the first condition is drawn last, on top
        values = curves(name, "no_expert_accuracy")
        style = "--" if name.startswith("control") else "-"
        ax.plot(steps, values.T, color=COLORS[name], linewidth=0.9, alpha=0.35, linestyle=style)
        ax.plot(steps, values.mean(0), color=COLORS[name], linewidth=3, linestyle=style, label=f"every expert removed; {name}")
    ax.axhline(1 / VALUE_COUNT, color="gray", linewidth=0.8, linestyle="--")
    ax.text(steps[-1], 1 / VALUE_COUNT, " guessing", va="center", fontsize=8, color="gray")
    ax.axvline(steps[-1] / 2, color="gray", linewidth=1)
    ax.set(xlabel="training step", ylabel="accuracy (or share of tokens)", xlim=(0, steps[-1]), ylim=(-0.02, 1.05),
           title="Planted router, open road; second stage starts at the grey line\n(thick: mean over seeds, thin: one seed; all measured at unlimited capacity)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5, frameon=False)
# END SOLUTION


# EXERCISE
# SECOND_STAGES = {}  # "switch to 1.0": {...}, "control: stays unlimited": {...}
# END EXERCISE
# SOLUTION
SECOND_STAGES = {
    "switch to 1.0": {"capacity_factor": 1.0},
    "control: stays unlimited": {"capacity_factor": math.inf},
}
# END SOLUTION

# HIDE
if MAIN:
    tests.test_accuracy_without_experts(accuracy_without_experts)
    tests.test_capacity_switch_branches_share_one_first_stage(run_capacity_switch)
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

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

SWITCH_SEEDS = (11, 23, 47, 59, 71)


def print_no_expert_accuracy(runs: list[dict[str, list[dict]]], at_steps: Sequence[int]) -> None:
    for name in runs[0]:
        rows = [{row["step"]: row for row in run[name]} for run in runs]
        for step in at_steps:
            values = [by_step[step]["no_expert_accuracy"] for by_step in rows]
            intact = min(by_step[step]["accuracy"] for by_step in rows)
            planted = np.mean([by_step[step]["planted_share"] for by_step in rows])
            print(f"{name:>36}, step {step:>3}: without experts {np.mean(values):.2f} {[round(v, 2) for v in values]}, "
                  f"intact at least {intact:.3f}, planted share {planted:.2f}")


if MAIN:
    switch_started = time.perf_counter()
    switch_runs = [run_capacity_switch(seed, SECOND_STAGES) for seed in SWITCH_SEEDS]
    print(f"CPU wall time: {time.perf_counter() - switch_started:.1f}s")
    print_no_expert_accuracy(switch_runs, at_steps=(180, 190, 210, 360))
    switch_figure, switch_axis = plt.subplots(figsize=(9.2, 5.2))
    plot_capacity_switch(switch_runs, switch_axis)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/capacity_switch.png" width="950">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - if you had logged only accuracy and routing, what would you say happened at step 180? What does the red line say, and what does the grey one rule out?**

<details><summary>Answer</summary>

Look at the black and blue lines first. At step 180 they barely move: the model stays right on at least 99% of the tokens, and it keeps sending them to the same experts. If you had only logged accuracy and routing, you would say that nothing happened.

The red line says otherwise. At step 180 the model gets 28% of the answers right without its experts, not far above guessing. Ten steps after the switch it's 66%, after 30 steps 83%, and at step 360 it's 95%. All five seeds do it.
The control had the same extra 180 steps and the same fresh optimizer, and it ends at 31%. So it isn't extra training that does this. It's the change of capacity.

In other words, the model stopped *needing* its experts, while its accuracy and its routing map looked the same all along.

Why would a full expert change what the *rest* of the model learns? You go first, in the next exercise.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise 13 - explain it, then test your explanation

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The task, the data and the router's weights are the same before and after step 180. Only the capacity changed, and yet the model learned to do without its experts.

**Your explanation first.** Write down two sentences before you scroll on (the code below runs our test and gives it away):

- Why would a full expert change what the *rest* of the model learns?
- What would you change in the training run to prove yourself wrong, and what would you see if you were?

<details><summary>Our explanation, our test, and the function you'll write</summary>

**The explanation.** Think about one dropped token. It gets nothing from the expert layer, but its answer still counts in the loss. The only way to get it right is for attention to write the answer by itself.
And nothing in the task tells attention which tokens to do this for, so what it learns for the dropped ones it can use for all of them.

**The test.** If that's right, it isn't the dropping that matters but the *loss on the dropped tokens*. So we make the same switch, again with about 12% of tokens dropped, and leave the dropped tokens out of the loss.

**The function.** Write `served_token_loss(logits, sequences, kept)`: the mean cross-entropy over the tokens an expert had room for. `kept` has shape `(batch, sequence - 1)`, like `logits` without its last axis, and is True exactly at those tokens (never at a position that isn't an operation).

</details>

**Make a prediction first,** once you've read our test: where will the no-expert accuracy end up now, near the red line, near the grey one, or in between? And what does your own explanation predict for it?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def served_token_loss(logits, sequences, kept):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def served_token_loss(logits: t.Tensor, sequences: t.Tensor, kept: t.Tensor) -> t.Tensor:
    """The task loss over the tokens that got their expert; dropped tokens don't count."""

    return F.cross_entropy(logits[kept], sequences[:, 1:][kept])
# END SOLUTION

# HIDE
if MAIN:
    tests.test_served_token_loss_skips_dropped_tokens(served_token_loss)
# END HIDE

if MAIN:
    COLORS["1.0, dropped tokens not in the loss"] = "#2a7f62"
    masked_stage = {"1.0, dropped tokens not in the loss": {"capacity_factor": 1.0, "loss_fn": served_token_loss}}
    masked_runs = [run_capacity_switch(seed, masked_stage) for seed in SWITCH_SEEDS]
    print_no_expert_accuracy(masked_runs, at_steps=(180, 190, 210, 360))
    masked_figure, masked_axis = plt.subplots(figsize=(9.2, 5.2))
    plot_capacity_switch([{**switched, **masked} for switched, masked in zip(switch_runs, masked_runs)], masked_axis)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/capacity_switch_masked_loss.png" width="950">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - where did the green line go? Does our explanation survive it, and does yours?**

<details><summary>Answer</summary>

The green line ends at 0.30, next to the control (0.31) and far from the red one (0.95), in every seed. The one thing we changed is whether the model is asked to get the dropped tokens right anyway. (The green and red runs both drop about 12% of the tokens, but not exactly the same ones: once the weights differ, so do a few routes.)

So our explanation passes a test it could have failed: the signal that teaches the model to do without its experts is the loss on tokens that didn't get one.
The run doesn't say *what in the model* changed. Only the router's weights were frozen; attention, the embeddings, the norms and the experts were all free to move. The next section looks at attention's part.

It also tells you where to look in a bigger model. A dropped token there still counts in the loss, so every overflow is a small push towards doing without the experts.
Whether that push matters in a model with many layers, more experts and more slack is a question for an experiment, not something this toy can settle.

</details>

**Try it yourself.** Run the experiment backwards: a first stage at 1.0 and a second one at unlimited capacity. Does the model learn to need its experts again?

```python
for seed in SWITCH_SEEDS:
    model, streams = build_road_model(seed, routing="planted", road="open")
    before = train_stage(model, streams, seed, capacity_factor=1.0)[-1]
    after = train_stage(model, streams, seed, capacity_factor=math.inf, start_step=180)[-1]
    print(seed, round(before["no_expert_accuracy"], 2), "->", round(after["no_expert_accuracy"], 2))
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How many drops does it take, and which road carries the answer?

You've seen what happens between no drops and 12%. Now train separate models at four capacities, from 0.5 (many drops) to unlimited (none), with a planted and with a learned router. There's a trap here. Capacity also matters when you *measure*: a token that was dropped anyway can't lose its expert a second time.
To keep the two apart, the cell below measures every model at unlimited capacity, where nothing is dropped, and then measures the same trained weights again at 1.0.

One more control is missing. So far you've removed the experts and asked what attention can do alone. Now do the reverse: take the *trained* open-road weights and switch the block to your `ClosedRoadBlock`.
Attention still tells the router and experts what they need, but it can no longer write into the residual stream itself, so the experts have to give the answer. No retraining: this is an ablation of attention's direct write.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** a training capacity of 1.5 leaves only about 3% of the planted router's tokens without an expert. Will a token that loses its own expert pay about as much as in a model that never saw a drop (2 to 3 nats), or about as little as at 1.0 (under 0.4)?

**Then a second one, about both roads:** the *planted* models trained at unlimited capacity get every answer right when intact, and about 0.3 to 0.6 without experts. What accuracy is left if you keep the experts and remove attention's direct write instead?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def accuracy_without_attention_write(
    model: SparseMoETransformer, streams: MixedSequenceStreams, capacity_factor: float = math.inf
) -> float:
    """Accuracy of the same trained weights when attention can inform the experts but not write to the residual."""

    rewired = use_block_class(copy.deepcopy(model), ClosedRoadBlock)
    return evaluate_sparse(rewired, streams.final_test_sequences, capacity_factor=capacity_factor)[0]


def run_capacity_sweep(
    seeds: Sequence[int] = (7, 19, 31),
    capacities: Sequence[float] = (0.5, 1.0, 1.5, math.inf),
    routings: Sequence[str] = ("planted", "learned"),
) -> list[dict]:
    """Open-road models trained at each capacity; both ablations at unlimited capacity, and the first also at 1.0."""

    rows = []
    for routing in routings:
        for seed in seeds:
            for capacity in capacities:
                model, streams = train_road_condition(seed, routing=routing, road="open", capacity_factor=capacity)
                unlimited = measure_road_model(model, streams, capacity_factor=math.inf)
                limited = measure_road_model(model, streams, capacity_factor=1.0)
                rows.append({
                    "routing": routing,
                    "seed": seed,
                    "train_capacity": capacity,
                    "dropped_in_training": model.training_dropped_fraction,
                    "own_expert_loss_change": unlimited["own_expert_loss_change"],
                    "no_expert_accuracy": unlimited["no_expert_accuracy"],
                    "no_attention_write_accuracy": accuracy_without_attention_write(model, streams),
                    "own_expert_loss_change_at_1": limited["own_expert_loss_change"],
                })
    return rows


if MAIN:
    sweep_started = time.perf_counter()
    sweep = run_capacity_sweep()
    print(f"CPU wall time: {time.perf_counter() - sweep_started:.1f}s")
    print("one value per seed; 'dropped' is the share of tokens dropped over all training batches")
    print(f"{'':>31}{'own-expert loss change (nats)':<42}{'accuracy at unlimited capacity':<40}")
    print(f"{'router':>8} {'trained at':>10} {'dropped':>8}   {'at unlimited':<21}{'at 1.0':<21}{'experts removed':<21}attention's write removed")
    for routing in ("planted", "learned"):
        for capacity in (0.5, 1.0, 1.5, math.inf):
            chosen = [row for row in sweep if row["routing"] == routing and row["train_capacity"] == capacity]
            cells = [
                " ".join(f"{row[key]:.2f}" for row in chosen)
                for key in ("own_expert_loss_change", "own_expert_loss_change_at_1", "no_expert_accuracy", "no_attention_write_accuracy")
            ]
            dropped = np.mean([row["dropped_in_training"] for row in chosen])
            print(f"{routing:>8} {capacity:>10} {dropped:>8.1%}   " + "".join(f"{cell:<21}" for cell in cells))
    more_learned = run_capacity_sweep(seeds=(1, 2, 3, 4), capacities=(math.inf,), routings=("learned",))
    print("learned router trained at unlimited capacity, four more seeds: experts removed",
          [round(row["no_expert_accuracy"], 2) for row in more_learned],
          "attention's write removed", [round(row["no_attention_write_accuracy"], 2) for row in more_learned])
    shortcut_figure = plot_learned_shortcut(
        sweep, root_dir / chapter / "exercises" / section / "media" / "learned_shortcut.png"
    )
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/learned_shortcut.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - how many drops does it take? And which road carries the answer in the planted models that never saw one?**

<details><summary>Answer</summary>

The red lines in the two right-hand panels remove the experts; the green ones remove attention's direct write. High means the model can do without that road.

- **A few drops are enough.** At a training capacity of 1.5 only 3% of the planted router's tokens are dropped, and the own-expert loss change is already down to 0.18 to 0.66 nats. With no drops at all it's 2.12 to 2.86, and at 1.0 it's 0.07 to 0.37.
- **Without drops, the planted models need both roads.** If they simply answered through their experts, removing attention's write would leave accuracy near 1. It doesn't.
  With the experts removed they get 0.35 to 0.56 right. With attention's write removed they get 0.36 to 0.71. Intact, they get everything right. So neither road is enough alone, and neither is idle: the answer is put together from both.
- **With drops, attention carries it.** The models trained at 1.0 get 0.88 to 0.99 right without experts, and only 0.05 to 0.35 without attention's write.
  That second number can fall below guessing (0.2), so on their own these experts often point to a wrong answer.
- **It's what happened in training that counts, not the capacity you measure at.** Measured at 1.0, the unlimited-capacity weights still pay 1.83 to 2.45 nats. The two loss columns of the table are close to each other in every row; the rows are far apart.
- **Drops aren't the only thing that favours attention.** Models with a *learned* router can lean on attention even when nothing is ever dropped, but how much depends on the seed: over seven seeds they get 0.60 to 0.98 right without experts. The three lines in the figure happen to be close together; the four extra seeds printed above spread much wider.
  One possible reason is that early in training a learned router keeps changing its mind about which expert gets a token, which makes attention the steadier route. This run doesn't test that.

So don't picture a road that's either used or not. These models share the work between two roads, and in the planted ones a full expert now and then is enough to move most of it to attention.
One ablation would have hidden that. The large loss without experts looks like "attention does nothing here" until you remove attention's write as well. When you want to know what a model relies on, ablate each road, and compare with the model intact.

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

**Question - which experts does this router use, and does the damage follow?**

<details><summary>Answer</summary>

With nothing to balance it, this router collapsed onto expert 0, and the ablation map is that same single column: the map still follows the routing, because the experts are still the only road. The accuracy of 0.495 is what the collapse costs.
At `capacity_factor=1.0` one expert has room for 3 of a sequence's 8 operation tokens (a third of 8, rounded up), so 5 of 8 are dropped, and behind a closed road a dropped token can only guess. Try `play_aux = 0.2`, or `play_road = "open"`, and compare.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Four ways of training the router, from balanced to fully collapsed, all score 0.99 to 1.00, and removing each token's own expert costs 0.04 to 0.09 nats. Accuracy can't see routing, and a small ablation loss doesn't tell you what took the expert's place.
- A routing map tells you **which** expert an operation uses. It doesn't tell you **how much** the model needs it: behind an open road, a planted token that lost its expert paid 0.07 to 0.34 nats, although the split was as clean as it gets.
- What a model needs can change while accuracy and routing stay put. When experts started running full at step 180, accuracy without experts went from 0.28 to 0.95; without the switch it ended at 0.31.
- The loss on the dropped tokens is what does it. Leave them out of the loss, and the model goes on needing its experts.
- Models trained without drops share the work: neither the experts nor attention's write is enough alone. Models trained with drops can do nearly everything with attention.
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
We'll need several sets of them: one to look at the routes and choose which experts to remove, and others to score the removal on. If one set did both jobs, "the most-used expert" would be picked on the very texts it's judged by. No text appears in two sets, and the cell below checks that.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from part2_mixture_of_experts.utils import (
    DOMAINS,
    encode_domains,
    expert_load_entropy,
    load_granite_moe,
    assert_disjoint_texts,
    loss_by_domain,
    make_disjoint_domain_texts,
    moe_block,
    plot_quiz_runs,
)

if MAIN:
    real_device = t.device("cuda" if t.cuda.is_available() else "cpu")
    granite, granite_tokenizer = load_granite_moe(real_device)
    GRANITE_LAYERS = len(granite.model.layers)
    GRANITE_EXPERTS = granite.config.num_local_experts
    GRANITE_TOP_K = granite.config.num_experts_per_tok
    QUIZ_SETS = ("key", "check 1", "check 2")
    TEXT_SETS = make_disjoint_domain_texts(
        ["lesson: choose", "lesson: score"]
        + [f"{name}: {use}" for name in QUIZ_SETS for use in ("choose", "score 1", "score 2", "score 3")],
        n=48,
    )
    assert_disjoint_texts(TEXT_SETS)  # no text is ever used both to choose experts and to score their removal
    domain_texts = TEXT_SETS["lesson: choose"]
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

Write `router_choices(model, tokens, layer, attention_mask=None)`, which runs the model once on `tokens` (shape `(batch, seq)`) and returns the experts the router of `layer` picked for every token, shape `(batch, seq, top_k)`.

Texts in a batch have different lengths, so the tokenizer fills the shorter ones up with padding tokens, for this model on the left. `attention_mask` is 1 at real tokens and 0 at padding.
Pass it on to the model: without it, real tokens attend to the padding in front of them, their hidden states change, and so do their routes.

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
# def router_choices(model, tokens: t.Tensor, layer: int, attention_mask: t.Tensor | None = None) -> t.Tensor:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def router_choices(model, tokens: t.Tensor, layer: int, attention_mask: t.Tensor | None = None) -> t.Tensor:
    """Top-k expert ids, shape (batch, seq, top_k), that the router of `layer` picks for every token."""
    captured = {}

    def hook(module, inputs, output):
        captured["index"] = output[2]

    handle = moe_block(model, layer).router.register_forward_hook(hook)
    try:
        model(tokens, attention_mask=attention_mask)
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
A value of 1 means all 32 experts are used equally; lower means the router concentrates on fewer experts. It's the load entropy of Part 4, computed on real routes.

It also asks which experts are most enriched for digit tokens: how much more often than average a token routed to that expert is a digit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    PROBE_LAYER = 12
    domain_choices = {
        d: router_choices(granite, enc.input_ids, PROBE_LAYER, enc.attention_mask)[enc.attention_mask.bool()]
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
# ! TAGS: [html]

r'''
<img src="media/granite_expert_usage.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - does the router treat the three kinds of text differently? And what can't this plot tell you?**

<details><summary>Answer</summary>

Each group of three bars is one expert; the bar heights are the share of that kind of text's routing slots it took.
Arithmetic has the lowest load entropy (0.83, against 0.90 for code and 0.92 for prose): its routes pile onto fewer experts, and some experts (the digit-enriched ones, with enrichment above 2) are clearly used more by sums than by stories.
So the router's choices do depend on the kind of text.

That's a fact about the *choices*, not about what the experts do. Part 4 showed that routes can differ clearly while removing an expert costs almost nothing. The next exercise asks the causal question.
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

Write a context manager `ablate_experts(model, layer, experts)`. Inside the `with` block, the router of `layer` can't choose any of `experts`, which is one expert number or a list of them: every token picks its top 8 from the remaining experts instead, with the gates renormalised over those 8.
Leaving the block restores the model exactly.

This is the ablation of Part 4, done the way a router would do it. Zeroing an expert's gate after the choice would leave the token with only 7 experts; setting its logit to $-\infty$ before the top-k lets the router pick its next favourite.

Do it with a forward hook on the router that returns a replacement for `(router_logits, top_k_weights, top_k_index)`. The router's `top_k` attribute is the number of experts per token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @contextmanager
# def ablate_experts(model, layer: int, experts: int | Iterable[int]):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@contextmanager
def ablate_experts(model, layer: int, experts: int | Iterable[int]):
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
    score_texts = TEXT_SETS["lesson: score"]  # not the texts `most_used` was chosen on
    base_loss = loss_by_domain(granite, granite_tokenizer, score_texts)
    print("intact loss (nats):", {d: round(v, 3) for d, v in base_loss.items()})

    def loss_change(layer, experts):
        with ablate_experts(granite, layer, experts):
            ablated = loss_by_domain(granite, granite_tokenizer, score_texts)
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
# ! TAGS: [html]

r'''
<img src="media/granite_one_expert_removed.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - did the most-used expert matter more than the random ones? Which of its three bars does the usage plot explain, and which one doesn't it?**

<details><summary>Answer</summary>

Every bar is within about 0.012 nats of zero, against intact losses of 1.5 to 2.6 nats. Removing the most-used expert (13) raises the arithmetic loss by 0.0120 and *lowers* the code loss by 0.0111; the three random experts move the losses by up to 0.0099.
The usage plot explains one bar: prose hardly uses expert 13 in the first place. It doesn't explain the code bar, since code uses expert 13 a lot and does slightly better without it.
Popular or not, none of the four experts we removed is one the model can't do without on this text.
The toy behind its open road looked similar from the outside: routes that clearly depend on the input, and small damage. But similar maps don't mean the same cause, and nothing here shows what stands in for the missing expert in Granite.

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

In a trained 32-expert MoE, the router's choices depend on the kind of text: sums concentrate on fewer experts (load entropy 0.83) than stories do (0.92), and a handful of experts are enriched for digits.
Yet at layer 12, removing the most-used expert or any of three random ones moves the loss by at most about 0.01 nats. As in the toy, routes that look specialised don't tell you how much the model needs an expert; you have to remove it and measure.

## What you established

You built a sparse MoE layer from the router to the combine step, and then asked two questions of it: where do the tokens go, and which experts does the model need?

| What we think | The experiment behind it |
|---|---|
| Accuracy can't tell a collapsed router from a balanced one | four ways to train the router: all score 0.99 to 1.00, while the load entropy runs from 0 to 1 |
| A routing map says which expert an operation uses, not how much the model needs that expert | the same planted router behind two roads: a token that loses its own expert pays 0.07 to 0.34 nats behind the open one, and 2.2 to 3.0 behind the closed one |
| A model can stop needing its experts without any change in accuracy or routing | the capacity switch: accuracy without experts climbs from 0.28 to 0.95, and the control that never switches ends at 0.31 |
| The dropped tokens do this through the loss | the same switch, with the dropped tokens left out of the loss, ends at 0.30 |
| In Granite, which experts are busy depends on the kind of text, and the model gets by without any of the four we removed | expert usage at layer 12 for three kinds of text, and four removals there, one at a time: each moved the loss by about 0.01 nats at most |

Before you go on, cover the right column and say how we know each of these.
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
You've built a router, capacity and router losses, planted a router, closed the attention road, switched the capacity in the middle of training, and removed experts from a real model. We ran five more experiments with the same code and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a method, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It shows you exactly which part of your picture is off.

**How it works.** Each question shows its change as a diff against a call you made in this lesson. The questions are independent: none needs another's answer.
Write your answers, and one sentence of reasoning for each, in the answer cell, without running anything new first. Then run `quiz.score(my_answers)` and open the **Reveal** dropdowns.

**Scoring.** The right answer earns full points and any other answer nothing. There are 15 points in total. The score is for you: it isn't saved or sent anywhere.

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
## Q2. One expert goes down &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Planted router, open road. You trained 180 steps at unlimited capacity, then 180 more at 1.0, so that about 12% of *all* operation tokens found no room. By the end the model hardly needed its experts.

**This question changes.** The capacity stays unlimited this time, so nobody is ever dropped. Instead, from step 180 on, **expert 0** (the copy expert) is offline: during training it returns zeros. Experts 1 and 2 work as before. Five new seeds (101, 113, 127, 139 and 151).

```diff
- train_stage(model, streams, seed, start_step=180, capacity_factor=1.0)
+ train_stage(model, streams, seed, start_step=180, capacity_factor=math.inf, offline_experts=(0,))
```

At step 360 we remove **all three** experts and look only at the **successor and predecessor** tokens.

**What is the mean accuracy on those two operations, over the five seeds?** (Guessing among the five values gets 0.2.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.6 | 0.6 to 0.7 | 0.7 to 0.8 | 0.8 to 0.95 | 0.95 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Cut a whole token's worth &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 5 you removed one expert at a time at layer 12, and every kind of text barely noticed.

**This question changes.** We move to layer 20 and remove the **8 most-used experts** there at once, as many as a token normally uses.
"Most used" is counted over all three kinds of text together, on one set of texts; the loss is then measured on three other sets. No text is in two sets, or was used earlier in the lesson.

```diff
- loss_change(PROBE_LAYER, most_used)
+ loss_change(20, eight_most_used_at_layer_20)   # chosen on one set of texts, measured on three others
```

**Which kind of text loses the most: `CODE`, `PROSE` or `ARITHMETIC`?** Answer with one word.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. One expert from every layer &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Removing the most-used expert at layer 12 moved every kind of text by at most about 0.01 nats.

**This question changes.** We remove the most-used expert of **every** layer at the same time: one expert in each of Granite's 24 MoE layers, each chosen on one set of texts. The loss is measured on three other sets.

```diff
- with ablate_experts(granite, PROBE_LAYER, most_used):
+ with ExitStack() as stack:
+     for layer in range(GRANITE_LAYERS):
+         stack.enter_context(ablate_experts(granite, layer, most_used_at[layer]))
```

**By how much does the prose loss rise, averaged over the three sets of texts, in nats?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.22 | 0.22 to 0.6 | 0.6 to 1.2 | 1.2 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A closed road with half the room &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** Behind the closed road, the planted models got 0.89 to 0.90 of the final answers right at `capacity_factor=1.0`.

**This question changes.** The same planted router behind the same closed road, trained and measured at `capacity_factor=0.5`. Five new seeds (101, 113, 127, 139 and 151).

```diff
- train_road_condition(seed, routing="planted", road="closed")
+ train_road_condition(seed, routing="planted", road="closed", capacity_factor=0.5)
```

**What is its mean accuracy on the final data over the five seeds?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.5 | 0.5 to 0.7 | 0.7 to 0.85 | 0.85 or more |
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
from quiz import Interval, Quiz, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # CODE, PROSE or ARITHMETIC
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
    "Q2": Interval("a", points=3),
    "Q3": Word("ARITHMETIC", points=2, choices=("CODE", "PROSE", "ARITHMETIC")),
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

If you chose e, you read "every token goes to expert 0" as the worst case; the loss is a product, and its soft half was far from collapsed. If you chose d, you may have put it halfway between a balanced 1 and a collapsed 3.
</details>

<details>
<summary>Reveal - Q2: one expert goes down</summary>

With every expert removed, the models get **0.08, 0.42, 0.22, 0.16 and 0.19** of the successor and predecessor tokens right over seeds 101, 113, 127, 139 and 151 (mean **0.21**). On the *copy* tokens the same models get **1.00**.

**Answer: a.**

**The mental model.** In the capacity switch, tokens of *every* operation were sometimes left without an expert and still counted in the loss, and the model learned to answer all three without experts. Here only copy tokens are left without one:
we planted that split, and in all fifteen runs not one successor or predecessor token went to expert 0 (printed below). The model learns to copy without experts, and the loss on the other two operations gives it no reason to do the same for them: their experts still work.
So the push away from the experts goes where the loss on unserved tokens is, one operation at a time. It isn't a general change in how the model works.

If you chose e or d, you carried the result of the capacity switch over without its cause. If you chose b or c, you expected what the model learns for copying to spill over; successor and predecessor don't gain anything. They even end a little lower than at step 180 (0.33 on average).
</details>

<details>
<summary>Reveal - Q3: cut a whole token's worth</summary>

Rise in loss after removing layer 20's 8 most-used experts, on the three scoring sets: **code 0.015, 0.011, 0.018**, **prose 0.070, 0.058, 0.067**, **arithmetic 0.348, 0.334, 0.328**.

**Answer: ARITHMETIC.**

**The mental model.** At layer 12 you saw that sums pile onto fewer experts than the other two kinds of text (load entropy 0.83), and that the most-used expert overall was one that prose hardly touches. Kinds of text that concentrate decide which experts are "most used".
The same happens at layer 20: sums give those 8 experts 79% of their routing slots (printed below), so the cut takes away most of what sums use.

The other two hold a surprise you couldn't have derived. Code gives the same 8 experts 49% of its slots and prose only 25%, yet the cut costs prose about four times as much as code. So routing share doesn't predict the size of the damage here either, the same lesson as Part 4.
We don't know why code recovers so well; its other experts may be better stand-ins, or these templated snippets may be easy to finish without them.

If you chose prose, you may have used "prose has the highest loss" as "prose is the most fragile"; the intact loss doesn't say which experts a kind of text can do without.
</details>

<details>
<summary>Reveal - Q4: one expert from every layer</summary>

Removing each layer's most-used expert, all 24 at once, raised the prose loss by **0.143, 0.136 and 0.130** nats on the three scoring sets (mean **0.136**). Code rose by 0.151 to 0.162 and arithmetic by 0.112 to 0.123.

**Answer: b.**

**The mental model.** One expert at layer 12 cost at most about 0.01 nats. Twenty-four such cuts together cost 0.11 to 0.16 nats, around ten times that or more, on every kind of text.
Each cut makes some tokens settle for their ninth-favourite expert in that layer, and small errors can pile up through 24 layers.

Does it matter *which* expert goes? The control removes one random expert from every layer, five times over. Prose then rose by 0.031, 0.012, 0.009, 0.059 and -0.024 nats, less in every draw than with the most-used experts.
For code that isn't so: four draws cost 0.02 to 0.06 nats, but one cost 0.191, more than the most-used experts did. And in the second check run below, one draw cost arithmetic 0.32 nats, against 0.10 to 0.11 for the most-used experts.
So the most-used experts cost more than the *average* random draw (for every kind of text, in all three runs), and an unlucky draw can still cost more than they do. (The random draws only leave out each layer's most-used expert, so they can include other popular ones.)
"No single expert is necessary" is a statement about one cut at a time, not about the experts as a group.

If you chose c, you may have multiplied 24 cuts by 0.01 nats. But 0.01 was the *largest* move of any kind of text at layer 12, and prose moved by 0.002 there, so 0.24 is closer to a ceiling than to a typical sum.
If you chose a, you treated one negligible cut as evidence that every combination of such cuts is negligible. If you chose d or e, you expected a layer without its favourite expert to break; the other 31 experts still stand in at every layer.
</details>

<details>
<summary>Reveal - Q5: a closed road with half the room</summary>

The planted closed-road models at `capacity_factor=0.5` get **0.740, 0.738, 0.741, 0.757 and 0.745** of the final answers right over seeds 101, 113, 127, 139 and 151 (mean **0.744**). On average **31.8%** of the operation tokens are dropped.

**Answer: d.**

**The mental model.** Behind a closed road, a dropped token has neither an expert nor attention: it can only guess among the five values, which is right about 20% of the time (the no-expert control in Part 4). A token that gets its expert is almost always right.
So accuracy is close to `(1 - dropped) * 1 + dropped * 0.2`: with 31.8% dropped that gives 0.75, against the measured 0.744.
Halving the capacity mostly moves the dropped fraction, and the prediction is arithmetic once you know nothing else can answer.

If you chose e, you expected capacity not to matter, which is true behind an open road but not a closed one. If you chose c, you may have counted only the 68% that got an expert; the dropped tokens still guess, and one guess in five is right. If you chose a or b, you expected the missing capacity to cost more than the tokens it drops.
</details>

## The key runs

The cell below reruns all five quiz experiments, prints the numbers the Reveals quote, checks them against the key above, and repeats the four measured questions on two more sets of seeds and texts to show the key doesn't hang on one draw.
It takes about six minutes on a busy laptop, less on an idle one (the toy models train on one CPU core).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from contextlib import ExitStack


def interval_letter(value: float, edges: Sequence[float]) -> str:
    """The interval a to e that `value` falls in; each interval includes its lower edge."""
    return "abcde"[sum(value >= edge for edge in edges)]


QUIZ_EDGES = {"Q1": (1.0, 1.4, 2.0, 2.8), "Q2": (0.6, 0.7, 0.8, 0.95), "Q4": (0.05, 0.22, 0.6, 1.2), "Q5": (0.3, 0.5, 0.7, 0.85)}
QUIZ_LAYER = 20


def no_expert_accuracy_by_operation(model: SparseMoETransformer, streams: MixedSequenceStreams) -> list[float]:
    """Accuracy on copy, successor and predecessor tokens with every expert removed, at unlimited capacity."""
    sequences = streams.final_test_sequences
    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    with t.inference_mode():
        logits = model(inputs, capacity_factor=math.inf, ablate_experts=(0, 1, 2), moe_token_mask=mask).logits
    right = logits.argmax(-1).eq(sequences[:, 1:]).float()
    return [float(right[inputs.eq(REGIME_TOKEN_OFFSET + operation)].mean()) for operation in range(3)]


def toy_quiz_runs(seeds: Sequence[int]) -> dict[str, list[float]]:
    """Q2 and Q5 for each seed, with the numbers their Reveals quote."""
    runs = defaultdict(list)
    for seed in seeds:
        model, streams = build_road_model(seed, routing="planted", road="open", capacity_factor=math.inf)
        train_stage(model, streams, seed, capacity_factor=math.inf, probe_every=180)
        _, *before = no_expert_accuracy_by_operation(model, streams)
        train_stage(model, streams, seed, start_step=180, capacity_factor=math.inf, offline_experts=(0,), probe_every=180)
        copied, *others = no_expert_accuracy_by_operation(model, streams)
        runs["Q2: successor and predecessor tokens sent to expert 0"].append(float(routing_by_regime(model, streams.final_test_sequences)[1:, 0].mean()))
        runs["Q2"].append(mean(others))
        runs["Q2: the same at step 180"].append(mean(before))
        runs["Q2: copy tokens"].append(copied)
        model, streams = train_road_condition(seed, routing="planted", road="closed", capacity_factor=0.5)
        accuracy, moe_output = evaluate_sparse(model, streams.final_test_sequences, capacity_factor=0.5)
        runs["Q5"].append(accuracy)
        runs["Q5 dropped"].append(moe_output.capacity.dropped_fraction)
    return runs


def granite_usage(texts: dict[str, list[str]]) -> t.Tensor:
    """How often each layer's router picks each expert on each kind of text, shape (kinds, layers, experts)."""
    counts = t.zeros(len(DOMAINS), GRANITE_LAYERS, GRANITE_EXPERTS, dtype=t.long)
    captured = {}
    handles = [  # router_choices for every layer in one forward pass
        moe_block(granite, layer).router.register_forward_hook(
            lambda module, inputs, output, layer=layer: captured.__setitem__(layer, output[2])
        )
        for layer in range(GRANITE_LAYERS)
    ]
    try:
        for kind, enc in enumerate(encode_domains(granite_tokenizer, texts, real_device).values()):
            with t.inference_mode():
                granite(**enc)
            real_tokens = enc.attention_mask.bool().reshape(-1)
            for layer in range(GRANITE_LAYERS):
                picks = captured[layer][real_tokens]
                counts[kind, layer] = t.bincount(picks.flatten(), minlength=GRANITE_EXPERTS).cpu()
    finally:
        for handle in handles:
            handle.remove()
    return counts


def granite_quiz_runs(name: str, random_draws: int = 5) -> dict[str, dict[str, list[float]]]:
    """Q3 and Q4: experts chosen on one set of texts, loss changes measured on three others."""
    usage_counts = granite_usage(TEXT_SETS[f"{name}: choose"]).sum(0)
    top8 = usage_counts[QUIZ_LAYER].topk(GRANITE_TOP_K).indices.tolist()
    most_used_at = usage_counts.argmax(dim=1).tolist()
    generator = t.Generator().manual_seed(QUIZ_SETS.index(name))
    random_at = [  # the control for Q4: one random expert per layer, never that layer's most-used one
        [(most + int(t.randint(1, GRANITE_EXPERTS, (1,), generator=generator))) % GRANITE_EXPERTS for most in most_used_at]
        for _ in range(random_draws)
    ]
    score_sets = [TEXT_SETS[f"{name}: score {k}"] for k in (1, 2, 3)]
    intact = [loss_by_domain(granite, granite_tokenizer, texts) for texts in score_sets]

    def rises(cuts: dict[int, int | list[int]]) -> dict[str, list[float]]:
        """The rise in loss on each scoring set with `cuts` = {layer: experts} removed at the same time."""
        with ExitStack() as stack:
            for layer, experts in cuts.items():
                stack.enter_context(ablate_experts(granite, layer, experts))
            cut = [loss_by_domain(granite, granite_tokenizer, texts) for texts in score_sets]
        return {d.upper(): [after[d] - before[d] for after, before in zip(cut, intact)] for d in DOMAINS}

    draws = [rises(dict(enumerate(experts))) for experts in random_at]
    layer_usage = t.stack([granite_usage(texts)[:, QUIZ_LAYER] for texts in score_sets]).sum(0).float()
    return {
        "Q3": rises({QUIZ_LAYER: top8}),
        "Q3 share of slots": {d.upper(): [float(layer_usage[k, top8].sum() / layer_usage[k].sum())] for k, d in enumerate(DOMAINS)},
        "Q4": rises(dict(enumerate(most_used_at))),
        "Q4 random": {d.upper(): [mean(draw[d.upper()]) for draw in draws] for d in DOMAINS},  # one value per draw
    }


def mean(values):
    return sum(values) / len(values)


if MAIN:
    quiz_started = time.perf_counter()
    if real_device.type == "cuda":
        t.cuda.reset_peak_memory_stats()
    one_sided = load_balancing_loss(t.tensor([[0.5, 0.25, 0.25]]).repeat(12, 1), t.zeros(12, 1, dtype=t.long))
    key_runs = {"Q1": float(one_sided)}
    toy_sets = {"key": (101, 113, 127, 139, 151), "check 1": (211, 223, 227, 229, 233), "check 2": (307, 311, 313, 317, 331)}
    toy_runs = {name: toy_quiz_runs(seeds) for name, seeds in toy_sets.items()}
    granite_runs = {name: granite_quiz_runs(name) for name in QUIZ_SETS}
    print(f"Q1 load-balancing loss: {key_runs['Q1']:.4f}")
    for name in QUIZ_SETS:
        for question, values in toy_runs[name].items():
            print(f"{name:>8} {question}: {[round(v, 3) for v in values]}, mean {mean(values):.3f}")
        for question, by_kind in granite_runs[name].items():
            print(f"{name:>8} {question}:", {d: [round(v, 3) for v in vs] for d, vs in by_kind.items()})
    print(f"Quiz runs: {time.perf_counter() - quiz_started:.0f}s" + (
        f", peak GPU memory {t.cuda.max_memory_allocated() / 2**30:.1f} GB" if real_device.type == "cuda" else ""))

if MAIN:
    def measured_key(toy: dict, granite_part: dict) -> dict[str, str]:
        return {
            "Q1": interval_letter(key_runs["Q1"], QUIZ_EDGES["Q1"]),
            "Q2": interval_letter(mean(toy["Q2"]), QUIZ_EDGES["Q2"]),
            "Q3": max(granite_part["Q3"], key=lambda kind: mean(granite_part["Q3"][kind])),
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
            {"title": "Q2: copy expert offline, then all removed", "ylabel": "accuracy on successor and predecessor",
             "values": {name: runs["Q2"] for name, runs in toy_runs.items()}, "edges": QUIZ_EDGES["Q2"], "key": "a",
             "ylim": (-0.05, 1.05)},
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

What to notice: Q1 is a single exact number. In Q2 the models scatter widely, from 0.08 to 0.53, but all fifteen stay below the 0.6 edge.
Q3's arithmetic bar is five times as high as the next one. Q4's nine sets of texts give 0.13 to 0.18 nats. Q5's fifteen models land between 0.73 and 0.76, all above the 0.7 edge.

</details>

**What this quiz tested.**

- Q1: reading the load-balancing loss as importance times load, not as a collapse alarm.
- Q2: whether you took a result from the capacity switch ("the experts become unnecessary") or its cause (the loss on tokens without an expert).
- Q3: which kind of text decides what "most used" means, and so pays for a large cut.
- Q4: whether "no single expert is necessary" adds up when the small cuts are made in every layer at once.
- Q5: what capacity costs when the experts are the only road.

**Try it yourself.** Take a different expert offline in Q2, or two at once, and see which operations the model learns to answer without experts.

```python
model, streams = build_road_model(101, routing="planted", road="open", capacity_factor=math.inf)
train_stage(model, streams, 101, capacity_factor=math.inf)
train_stage(model, streams, 101, start_step=180, capacity_factor=math.inf, offline_experts=(1, 2))
print(no_expert_accuracy_by_operation(model, streams))  # copy, successor, predecessor
```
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
## Bonus exercises

None of these is needed for the main lesson, so pick what interests you.

### Bonus exercise 1 - generate text with a cache

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 30 minutes on this exercise.
> ```

A decoder that generates one token at a time shouldn't recompute the keys and values of the whole prompt at every step. Our supplied attention already accepts and returns them: `self.attention(x, past_kv)` returns `(output, (keys, values))`.

**Make a prediction first:** With unbounded capacity, will decoding one token at a time give the same logits as one full forward pass? And with a finite capacity?

<details><summary>Check your prediction</summary>

With unbounded capacity, yes, up to rounding. With a finite one, no: slots are counted within each forward call, so feeding one token at a time gives every token a fresh, empty buffer, and nobody is dropped.

</details>

Write three methods.

**`CachedMoETransformerBlock.forward`** is your block's `forward` with one more argument, `past_kv`, which goes to the attention. It returns `(hidden, cache, moe_output)`.

**`CachedMoETransformer.forward(input_ids, ...)`**

1. Add token and position embeddings. With caches, the first new position is the number of tokens already cached.
2. Run the blocks, giving block `i` its own `caches[i]` as `past_kv`, and pass the other arguments on.
3. Return `ModelOutput(logits, moe_outputs, caches)`, where `caches` is a tuple with one new cache per block, or `None` unless `use_cache`.

Raise a `ValueError`, worded as you like, if the caches can't be right: some layers have one and others don't, keys and values differ in shape, the batch, head or head-dimension sizes don't fit the model, the layers hold different numbers of tokens, or the sequence would run past `max_seq_len`.

**`CachedMoETransformer.greedy_generate(input_ids, max_new_tokens)`** feeds the prompt once, then one new token at a time with the caches, always taking the largest logit, at `capacity_factor=math.inf`. It returns the prompt with the new tokens appended.

<details><summary>Expected output</summary>

```text
unbounded full and tokenwise cached logits agree
finite-capacity full pass keeps 4 assignments (2 rows of 6 tokens); token chunks keep 12
greedy cache output matches full-prefix argmax
malformed caches raise ValueError
```

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class CachedMoETransformerBlock(MoETransformerBlock):
#     def forward(self, hidden, *, past_kv=None, token_mask=None, capacity_factor=None, ablate_experts=()):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class CachedMoETransformerBlock(MoETransformerBlock):
    """Your block, with the attention cache going in and coming out."""

    def forward(
        self,
        hidden: t.Tensor,
        *,
        past_kv: tuple[t.Tensor, t.Tensor] | None = None,
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> tuple[t.Tensor, tuple[t.Tensor, t.Tensor], MoEForwardOutput]:
        attention_output, cache = self.attention(self.attention_norm(hidden), past_kv)
        hidden = hidden + attention_output
        moe_output = self.moe(
            self.moe_norm(hidden),
            token_mask=token_mask,
            capacity_factor=capacity_factor,
            ablate_experts=ablate_experts,
        )
        return hidden + moe_output.output, cache, moe_output
# END SOLUTION


# EXERCISE
# class CachedMoETransformer(SparseMoETransformer):
#     def __init__(self, config: MoEConfig):
#         super().__init__(config)
#         use_block_class(self, CachedMoETransformerBlock)

#     def forward(self, input_ids, *, caches=None, use_cache=False, capacity_factor=None, ablate_experts=(), moe_token_mask=None):
#         raise NotImplementedError()

#     def greedy_generate(self, input_ids, max_new_tokens):
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class CachedMoETransformer(SparseMoETransformer):
    """Your model with a key-value cache, and greedy generation on top of it."""

    def __init__(self, config: MoEConfig):
        super().__init__(config)
        use_block_class(self, CachedMoETransformerBlock)

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        caches: Sequence[tuple[t.Tensor, t.Tensor] | None] | None = None,
        use_cache: bool = False,
        capacity_factor: float | None = None,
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
                ablate_experts=ablate_experts,
            )
            new_caches.append(new_cache)
            moe_outputs.append(moe_output)
        logits = self.lm_head(self.final_norm(hidden))
        return ModelOutput(logits, tuple(moe_outputs), tuple(new_caches) if use_cache else None)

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
    tests.test_cached_and_full_passes_agree(CachedMoETransformer)
    tests.test_finite_capacity_resets_per_chunk_and_unbounded_greedy_is_exact(CachedMoETransformer)
    tests.test_malformed_caches_are_rejected(CachedMoETransformer)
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
### Bonus exercise 2 - send every token to one expert

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Removing an expert asks whether the model needs it. You can also ask what an expert *does*: send it every token, its own and the others', and see which ones it gets right.

Write a context manager `force_expert(model, expert)`. Inside the block, every block's router gives logit 30 to `expert` and -30 to the others; afterwards the model is as before. A forward hook that returns a tensor replaces the module's output, so hook `block.moe.router`.

**Make a prediction first:** take the planted model behind a closed road, trained without drops, and send every token to the copy expert. How many successor tokens will come out right?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @contextmanager
# def force_expert(model, expert: int):
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@contextmanager
def force_expert(model: SparseMoETransformer, expert: int):
    """Inside the block, every router sends every token to `expert`."""

    if not 0 <= expert < model.config.n_experts:
        raise ValueError("expert is outside the expert range.")

    def hook(module, inputs, logits):
        forced = t.full_like(logits, -30.0)
        forced[:, expert] = 30.0
        return forced

    handles = [block.moe.router.register_forward_hook(hook) for block in model.blocks]
    try:
        yield model
    finally:
        for handle in handles:
            handle.remove()
# END SOLUTION

# HIDE
if MAIN:
    tests.test_force_expert_sends_every_token_there_and_undoes_itself(force_expert)
# END HIDE

if MAIN:
    for seed in (7, 19, 31):
        forced_model, forced_streams = train_road_condition(seed, routing="planted", road="closed", capacity_factor=math.inf)
        forced_inputs, forced_targets = forced_streams.final_test_sequences[:, :-1], forced_streams.final_test_sequences[:, 1:]
        forced_mask = forced_inputs.ge(REGIME_TOKEN_OFFSET) & forced_inputs.lt(DATA_TOKEN_OFFSET)
        own_routes = routing_by_regime(forced_model, forced_streams.final_test_sequences)
        print(f"seed {seed}: accuracy on copy, successor, predecessor tokens when all of them go to one expert")
        for expert in range(3):
            with force_expert(forced_model, expert), t.inference_mode():
                guesses = forced_model(forced_inputs, capacity_factor=math.inf, moe_token_mask=forced_mask).logits.argmax(-1)
            right = guesses.eq(forced_targets).float()
            accuracies = [round(float(right[forced_inputs.eq(REGIME_TOKEN_OFFSET + k)].mean()), 2) for k in range(3)]
            print(f"  expert {expert}: {accuracies}, and its normal share of those tokens {[round(float(v), 2) for v in own_routes[:, expert]]}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - does each expert do one operation and nothing else? Check all three seeds before you answer.**

<details><summary>Answer</summary>

In seeds 7 and 19 each expert gets its own operation right every time and the other two almost never (0.06 at most). That's below guessing, because an expert doesn't guess: the copy expert confidently copies a value that should have been increased.
So here the experts really are specialists, and you've seen it by asking what they do instead of what happens without them.

Seed 31 is a warning. Its expert 1 gets successor *and* predecessor tokens right, and the normal routes on the right of the line show why: nearly all predecessor tokens go to expert 1, although we planted them for expert 2.
The router's weights are frozen, but it reads what attention adds to its input too, and in this run attention tipped a whole operation over. With unlimited room nothing stops that, and one expert learned two jobs. Always look at the routes a model *has*, not at the ones you meant to give it.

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
### Bonus exercise 3 - test expert-label symmetry

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

Expert 0 is only called 0 because of the order in which we stored it. Write `permute_moe_experts(moe, permutation)`: a deep copy of the MoE in which new expert `j` is old expert `permutation[j]`. Move the router's rows (weight and bias) and the expert modules together, and the layer computes exactly what it did before.

<details><summary>Expected output</summary>

```text
coherently permuted and original outputs agree to floating precision
```

</details>

<details><summary>Hint</summary>

New expert `j` is old expert `permutation[j]`. Which old row must new router row `j` be, then?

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

**Question - in Part 4 we never averaged the routing maps of the learned routers over seeds. Why not?**

<details><summary>Answer</summary>

Expert numbers have no meaning of their own: expert 1 in one run may do the job of expert 2 in the next. An average over seeds would mix different jobs in one cell.
With a planted router we chose what each number means, so an average makes sense as long as the tokens really go where we planted them. Bonus exercise 2 showed a run where they don't: in seed 31, 99% of the predecessor tokens went to expert 1.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Bonus exercise 4 - paired effects of the two router losses

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Part 4 trained the same initialization four ways: with both losses, with each alone, with neither. Say some outcome comes out as `aux+z` 0.9, `aux-only` 0.8, `z-only` 0.3 and `neither` 0.1.
Adding the aux loss changes it by `0.9 - 0.3 = 0.6` when z-loss is on and by `0.8 - 0.1 = 0.7` when it's off, so the **main effect** of aux is their average, 0.65. The main effect of z is `((0.9 - 0.8) + (0.3 - 0.1)) / 2 = 0.15`.
The **interaction** is how much z-loss changes the effect of aux: `0.6 - 0.7 = -0.1`.

Write `paired_factorial_effects(condition_values)`, which takes such a dictionary for one seed and returns the three numbers as `aux_main_effect`, `z_main_effect` and `aux_z_interaction`. Raise a `ValueError` if the four conditions aren't all there.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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
    tests.test_paired_factorial_effects_are_signed_with_minus_without(paired_factorial_effects)
# END HIDE

if MAIN:
    for outcome in ("load_entropy", "dropped_fraction", "log_partition_rms"):
        effects = []
        for seed in (7, 19, 31):
            values = {row["condition"]: row[outcome] for row in factorial["rows"] if row["seed"] == seed and outcome in row}
            effects.append(paired_factorial_effects(values))
        print(f"paired effects on {outcome:>17s}: aux {[round(e['aux_main_effect'], 3) for e in effects]}, "
              f"z {[round(e['z_main_effect'], 3) for e in effects]}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - which of the two losses does what?**

<details><summary>Answer</summary>

One number per seed, each compared within one initialization. Adding the aux loss raises load entropy by 0.73 to 0.91 and lowers the dropped fraction by 0.34 to 0.44 in every seed. Adding z-loss lowers the router's log-partition RMS by 1.7 to 2.0, which is what z-loss is for.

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
### Bonus exercise 5 - count the work

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Part 4 compared the sparse models with a dense one whose single FFN is as wide as one expert. Equal width isn't equal work. Our experts run on their whole buffers, padding included, and the router runs at **every** position, also where `token_mask` is False. The dense FFN runs only at the masked-in positions.

Write `measured_compute_accounting(model, moe_output, token_mask)`. It returns a dictionary of floats:

- `active_operation_tokens`: the number of True entries in the mask;
- `router_evaluated_positions`: all positions, times the number of layers;
- `sparse_executed_ffn_slots`: layers × batch × experts × `moe_output.capacity.capacity`;
- `dense_executed_ffn_slots`: layers × active tokens;
- `sparse_ffn_matmul_flops` and `dense_ffn_matmul_flops`: slots times `4 * d_model * d_expert` (two matrices, and a multiply and an add per entry);
- `sparse_router_matmul_flops`: `2 * d_model * n_experts` per router position.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def measured_compute_accounting(model, moe_output, token_mask) -> dict[str, float]:
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def measured_compute_accounting(
    model: nn.Module,
    moe_output: MoEForwardOutput,
    token_mask: t.Tensor,
) -> dict[str, float]:
    """Count executed FFN slots and matmul FLOPs for this section's implementations.

    Sparse experts execute one padded ``experts x capacity`` buffer per
    sequence. The dense control gathers exactly the active operation positions.
    Bias adds and GELU are excluded; router matmul FLOPs are reported separately.
    """

    if moe_output.router.logits.shape[:-1] != token_mask.shape:
        raise ValueError("token_mask must match the routed batch and sequence axes.")
    active_tokens = int(token_mask.sum().item())
    routed_positions = token_mask.numel()
    batch = token_mask.shape[0]
    sparse_slots = (
        model.config.n_layers
        * batch
        * model.config.n_experts
        * moe_output.capacity.capacity
    )
    dense_slots = model.config.n_layers * active_tokens
    ffn_flops_per_slot = 4 * model.config.d_model * model.config.d_expert
    router_flops = (
        2
        * model.config.n_layers
        * routed_positions
        * model.config.d_model
        * model.config.n_experts
    )
    return {
        "active_operation_tokens": float(active_tokens),
        "router_evaluated_positions": float(model.config.n_layers * routed_positions),
        "sparse_executed_ffn_slots": float(sparse_slots),
        "dense_executed_ffn_slots": float(dense_slots),
        "sparse_ffn_matmul_flops": float(sparse_slots * ffn_flops_per_slot),
        "dense_ffn_matmul_flops": float(dense_slots * ffn_flops_per_slot),
        "sparse_router_matmul_flops": float(router_flops),
    }
# END SOLUTION

# HIDE
if MAIN:
    tests.test_measured_ffn_accounting_matches_slots_and_keeps_router_overhead_separate(measured_compute_accounting)
# END HIDE

if MAIN:
    work_model, work_streams = build_road_model(7, routing="learned", road="open")  # the count doesn't depend on training
    work_inputs = work_streams.final_test_sequences[:, :-1]
    work_mask = work_inputs.ge(REGIME_TOKEN_OFFSET) & work_inputs.lt(DATA_TOKEN_OFFSET)
    work_output = work_model(work_inputs, capacity_factor=1.0, moe_token_mask=work_mask).moe_outputs[0]
    work = measured_compute_accounting(work_model, work_output, work_mask)
    print(f"executed FFN slots, sparse vs dense: {work['sparse_executed_ffn_slots']:.0f} vs {work['dense_executed_ffn_slots']:.0f}; "
          f"router positions {work['router_evaluated_positions']:.0f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - both models serve the same operation tokens. Why does the sparse one run more slots?**

<details><summary>Answer</summary>

The sparse layer runs 1620 FFN slots and the dense one 1440, although both serve the same 1440 operation tokens and the sparse one drops some of them. Each sequence has 8 operation tokens and 3 experts, so every expert gets `ceil(8 / 3) = 3` slots: 9 slots for 8 tokens.
The router adds a small matrix multiply at all 3060 positions.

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
### Bonus exercise 6 - what does the router know before it sees the operation?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

An operation token arrives at the router together with everything attention read from the tokens before it. Does that context already say which operation is coming? To find out, hide the token itself and try to read the operation off the router's probabilities.

**Hiding the token.** `delexicalized_router_event_features(model, sequences)` makes one copy of the row for every operation token in it ("event"), replaces only that one token with `BOS_TOKEN`, runs the model, and keeps the router probabilities at that position.
Everything before it stays, so the router still sees the context.
It returns `(features, labels)`: the router probabilities, of shape `(events, n_experts)`, and the hidden operations (0, 1 or 2), of shape `(events,)`. Go through the rows in order, and through each row from left to right.

**Reading it off.** A linear probe gives each operation a score: a weighted sum of the router probabilities plus a constant (the bias). `predict_router_probe(features, weights)` returns the operation with the highest score.
To choose the weights, ask for a score of 1 for the right operation and 0 for the other two (one-hot targets `Y`), and minimise the squared error plus a small penalty on large weights, $\lambda \lVert W \rVert^2$. That has a one-line answer, which `fit_router_probe(features, labels)` returns:
$$W = (X^\top X + \lambda I)^{-1} X^\top Y$$
where each row of `X` is one event's features with a 1 appended for the bias. The penalty (the "ridge") isn't decoration here. The router probabilities always sum to 1, so they add up to exactly the bias column, and many different $W$ give the same scores.
The penalty picks one with small weights; without it, $X^\top X$ can't be inverted.

<details><summary>Hint - how do I get one copy of the row per event?</summary>

`t.nonzero(operation_mask, as_tuple=True)` lists the row and the position of every operation token. What do you get if you index the inputs with that list of rows? You don't have to hide the tokens *after* the event. Why not?

</details>

<details><summary>Hint - the matrix inverse</summary>

You never need the inverse itself. `t.linalg.solve(A, B)` finds the $W$ with $AW = B$.

</details>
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

The printout shows three prefixes that differ only in the token you hid, so their features have to be identical. Now we'll use the probe on the balanced (`aux+z`) models of Part 4, one per seed. It's fitted on their dev data and scored on their final data, so it can't be right by memorising.

**Make a prediction first:** we'll fit the probe three times: with the operation token *visible* to the router, with the token *hidden*, and with the token hidden and the labels shuffled. How often will each of them be right? (Blind guessing is right a third of the time.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def router_event_features(model: SparseMoETransformer, sequences: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """The same features as yours, but the router gets to see the operation token."""

    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    with t.inference_mode():
        router = model(inputs, capacity_factor=math.inf, moe_token_mask=mask).moe_outputs[-1].router
    return router.probabilities[mask], inputs[mask] - REGIME_TOKEN_OFFSET


def probe_accuracies(model: SparseMoETransformer, streams: MixedSequenceStreams, seed: int) -> dict[str, float]:
    """Accuracy on final data of probes fitted on dev data; 'shuffled' is the mean over 16 shuffles of the dev labels."""

    accuracies = {}
    for name, get_features in (("visible", router_event_features), ("hidden", delexicalized_router_event_features)):
        dev_features, dev_labels = get_features(model, streams.dev_sequences)
        final_features, final_labels = get_features(model, streams.final_test_sequences)

        def accuracy(labels):
            guesses = predict_router_probe(final_features, fit_router_probe(dev_features, labels))
            return float(guesses.eq(final_labels).float().mean())

        accuracies[name] = accuracy(dev_labels)
    generator = t.Generator().manual_seed(seed)
    shuffles = [dev_labels[t.randperm(dev_labels.numel(), generator=generator)] for _ in range(16)]
    accuracies["hidden, shuffled labels"] = float(np.mean([accuracy(labels) for labels in shuffles]))
    return accuracies


if MAIN:
    for seed, balanced_model, balanced_streams in factorial["balanced"]:
        scores = probe_accuracies(balanced_model, balanced_streams, seed)
        print(f"seed {seed}, operation token " + ", ".join(f"{name}: {value:.3f}" for name, value in scores.items()))
    print(f"best possible guess from the operations so far: {prefix_only_operation_accuracy(9):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed 7, operation token visible: 0.899, hidden: 0.348, hidden, shuffled labels: 0.334
seed 19, operation token visible: 0.500, hidden: 0.341, hidden, shuffled labels: 0.338
seed 31, operation token visible: 0.620, hidden: 0.332, hidden, shuffled labels: 0.332
best possible guess from the operations so far: 0.364</pre>

</details>

**Question - what did hiding the token change? And how high could the hidden-token probe have got at best?**

<details><summary>Answer</summary>

With the token **visible**, the probe is right 0.90, 0.50 and 0.62 of the time. That's roughly how cleanly these three routers separate the operations: seed 7 is the tidy run, and in seed 19 an operation's favourite expert gets only 38% to 52% of its tokens (printed in Part 4). So the probe can read what is there.

With the token **hidden** it's right 0.33 to 0.35 of the time, no better than with shuffled labels. But look at how little there was to find. Every row contains all three operations, so late in a row the one that hasn't come up yet is more likely, and that is the only clue.
The best guesser who knows all operations so far gets 36.4%, and with 1440 test tokens chance alone moves a score by about one point.
So apart from chance, this score could only land between 33% and 36.4%, whatever the router does. A null result in such a narrow window means "a linear probe on the router's probabilities finds nothing". It doesn't mean "the router knows nothing".
A nonlinear probe, or one that reads the residual stream, might find something, and a task whose context gives more away would be a better test (see Further Research).

The distance between "visible" and "hidden" is the reason for hiding. A probe that can see the answer says how well the router reads its input. If you want to know what the router gets from context, take the answer away first.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Limitations

- The task has five target values, three operations, one small decoder layer, and deliberately biased router initialization. It is a controlled model organism.
- The full-vocabulary uniform chance line is `1/15`; a classifier restricted to the five known target tokens would instead have `1/5` chance. This evaluator applies no such restriction.
- Hiding the current operation token (Bonus exercise 6) doesn't erase what the earlier tokens say about it: here a guesser who knows them can reach 36.4%. That number belongs to this generated stream; on other data the context may give away much more.
- The capacity sweep changes how often tokens are dropped and nothing else, so it shows that drops move this toy's work onto attention. It doesn't show that drops are the only thing that does, or that large MoEs behave this way.
- Removing attention's direct write also changes what the final LayerNorm sees, and both ablations put a trained model in a state it never met in training. The two accuracies say what each road can do alone in these weights; they don't add up to a percentage split of the work.
- Three to seven seeds per result show whether a direction repeats. They are too few to pin down how large an effect is, and the spread between seeds is wide. Expert identities are not aligned across seeds.
- The positions are a fixed sinusoidal table. In a separate check with learned position embeddings (three seeds, not run on this page), a planted model trained at 1.0 still needed its experts much less than one trained without drops, but the gap was smaller and varied more. So take the direction as the result, not the sizes.
- The capacity switch uses a fresh optimizer and repeats the first stage's batches. The control does the same, so neither can explain the difference between them.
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
- Repeat Bonus exercise 6 on a stream whose operations follow a predictable schedule. Now the hidden-token probe has something to find: does it?
- Open the road part way: scale attention's write to the residual stream by a factor between 0 and 1 and find where the own-expert loss change collapses.
- The learned router's models lean on attention's direct write even when nothing is dropped. Track their routes and no-expert accuracy during training: does attention take over while the router is still changing its mind?

## Reading

- Shazeer et al., [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538)
- Fedus et al., [Switch Transformers](https://arxiv.org/abs/2101.03961)
- Zoph et al., [ST-MoE](https://arxiv.org/abs/2202.08906)
'''

