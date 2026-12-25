# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {
        "title": "The planted graph",
        "icon": "1-circle-fill",
        "subtitle": ""
    },
    {
        "title": "A real graph",
        "icon": "2-circle-fill",
        "subtitle": ""
    },
    {
        "title": "Do paths predict interventions?",
        "icon": "3-circle-fill",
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
# [8.7] Circuit Tracing with Attribution Graphs
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-2.png" width="350">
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
Build your first real attribution graph in [1.4.2]; this lesson tests graphs.

GPT-2 Small finishes *"The war lasted from the year 1732 to the year 17"* with years after 32. An attribution graph of
that prompt, built from transcoder features, credits twelve layer-0 features on the token `32`: remove them, it says,
and the model's preference for later years should fall by **4.64**. Remove them in GPT-2, and it falls by **0.35**. For
35 layer-8 features on the last ` 17`, the graph says 1.71 and GPT-2 says **2.16**.

Same graph, same arithmetic, one prediction thirteen times too large and one about right. An attribution graph is a
linear stand-in, made by holding parts of the model still. So we'll hold the same parts still in GPT-2 itself, one at
a time, and find out which of the graph's claims survive, and whether they were right for the reason the graph gives.

**In this section you will:**

- check, on a planted graph, when attribution and exact ablation agree, and when their units differ;
- build a transcoder attribution graph for GPT-2 with error nodes, and prune it by influence;
- turn graph paths into quantitative predictions, and write the intervention on GPT-2 that could prove them wrong;
- build a control at the same site that pushes equally hard, and see how much of a 30-fold advantage is left;
- freeze what the graph holds fixed, on two tasks, and find out which supernodes decide the result;
- explore your graph in an interactive viewer.

**Prerequisites:** [1.4.2] SAE Circuits (Parts 2 to 4), [6.4] Transcoders and Attribution Graphs, [8.2] Attribution
Patching and EAP.

**Setup:** Part 1 runs on a CPU in seconds. Parts 2 and 3 need a CUDA GPU with about 8 GB free, plus a one-off download
of GPT-2 Small's twelve released transcoders (about 1.8 GB). After the download, the whole notebook runs in about two
minutes on a laptop GPU.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The planted graph

A seven-node graph we wrote by hand, with one planted path from `France` to a `Paris`-vs-`Rome` logit. You score its
edges two ways, exactly and with integrated gradients, and measure how faithful and how minimal a candidate circuit is.

> ##### Learning Objectives
>
> - Compute exact edge-ablation effects and edge-gate integrated gradients, and explain why their units differ
> - Measure faithfulness and minimality of a candidate circuit, and see when they disagree

### 2️⃣ A real graph

GPT-2 Small with released per-layer transcoders. You build the local replacement model (frozen attention and LayerNorm,
error nodes), compute every direct edge between features, prune the graph by influence, and group it into supernodes.

> ##### Learning Objectives
>
> - Explain what freezing attention and LayerNorm does to the model, and why error nodes are needed
> - Compute each node's total influence on the output, and prune the graph to 80% of it
> - Measure how much of the graph's influence sits on error nodes

### 3️⃣ Do paths predict interventions?

The graph is linear, so it predicts what happens when you remove a group of features. You write the experiment that
could prove it wrong: remove the same features from GPT-2, against a matched control, and then hold still whatever the
graph assumed was still.

> ##### Learning Objectives
>
> - Turn a pruned graph into a quantitative prediction by propagating a removal through it
> - Implement the intervention on GPT-2 itself, and a control at the same layer and position that pushes equally hard
> - Compare predictions with attention free and frozen, with paired uncertainty over supernodes
> - Check whether a result over all the supernodes rests on a few of them
> - Read a two-by-two freezing experiment, including what it can't separate
> - Measure what is left of the graph's errors once attention and LayerNorm are both held still

### 🎯 Held-out Quiz

Six experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how integration steps, a parallel path, a smaller removal, a frozen LayerNorm, a missing layer and a new
>   prompt change a result you measured

### ☆ Bonus

An interactive graph viewer, the large-model version in [1.4.2], and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from __future__ import annotations

MAIN = __name__ == "__main__"

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch as t
import torch.nn.functional as F

if MAIN:
    import matplotlib.pyplot as plt

chapter = "chapter8_automated_circuits"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
section_dir = root_dir / chapter / "exercises" / "part7_attribution_graphs"
for path in [root_dir, root_dir / chapter / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part7_attribution_graphs.tests as tests
import part7_attribution_graphs.utils as utils
from part7_attribution_graphs.utils import Transcoder

if MAIN:
    device = "cuda" if t.cuda.is_available() else "cpu"
    print(f"torch={t.__version__} | device={device}")
    RUN_GPT2 = device == "cuda"
    if not RUN_GPT2:
        print("No CUDA GPU found: Part 1 runs on the CPU, and Parts 2 and 3 are skipped.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The planted graph
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A graph whose answer we know

Before we trust a graph built from a real model, we need a case where we know the answer. Here is one. Seven nodes with
names from the circuits literature, in topological order: a `France` feature, two attention heads, two MLPs, a
`capital=Paris` feature and a `Paris`-vs-`Rome` logit. Each node's value is its input plus the weighted sum of the nodes
before it, so the graph is linear and every path's contribution is the product of its edge weights.

```
France --1.00--> subject-router --1.20--> relation-lookup --1.10--> capital=Paris --1.30--> logit
                                                  \______________0.20______________________/
plus three weak distractor routes through syntax-router and style-cleanup
```

The planted path contributes 1.00 × 1.20 × 1.10 × 1.30 = 1.716 of the logit's 1.993. The `relation-lookup -> logit`
shortcut adds 0.24 and the distractors 0.037. The corrupt input switches `France` off, so the corrupt logit is 0.

The circuit and its forward pass are given.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class PlantedCircuit:
    node_names: tuple[str, ...]
    weights: t.Tensor  # (nodes, nodes): weights[source, target]
    clean_inputs: t.Tensor
    corrupt_inputs: t.Tensor
    target_node: str
    ground_truth_path: tuple[str, ...]


PLANTED_EDGES = {
    (0, 1): 1.00,
    (1, 2): 1.20,
    (2, 3): 1.10,
    (3, 6): 1.30,
    (2, 6): 0.20,
    (0, 4): 0.35,
    (4, 5): 0.25,
    (5, 6): 0.18,
    (1, 5): 0.12,
}


def make_planted_circuit(extra_edges: dict[tuple[int, int], float] | None = None) -> PlantedCircuit:
    names = (
        "feature:France",
        "head:subject-router",
        "mlp:relation-lookup",
        "feature:capital=Paris",
        "head:syntax-router",
        "mlp:style-cleanup",
        "logit:Paris-vs-Rome",
    )
    weights = t.zeros(len(names), len(names))
    for (source, target), weight in {**PLANTED_EDGES, **(extra_edges or {})}.items():
        weights[source, target] = weight
    clean = t.zeros(len(names))
    clean[0] = 1.0
    path = (names[0], names[1], names[2], names[3], names[6])
    return PlantedCircuit(names, weights, clean, t.zeros(len(names)), names[6], path)


def planted_metric(circuit: PlantedCircuit, edge_mask: t.Tensor | None = None, inputs: t.Tensor | None = None) -> t.Tensor:
    """Run the DAG with each edge's weight multiplied by `edge_mask` (default: all ones); return the target node."""
    weights = circuit.weights * (t.ones_like(circuit.weights) if edge_mask is None else edge_mask)
    values = []
    x = circuit.clean_inputs if inputs is None else inputs
    for node in range(len(circuit.node_names)):
        incoming = sum((values[s] * weights[s, node] for s in range(node)), t.tensor(0.0))
        values.append(x[node] + incoming)
    return values[circuit.node_names.index(circuit.target_node)]


def edge_list(circuit: PlantedCircuit) -> list[tuple[int, int]]:
    return [(int(s), int(d)) for s, d in zip(*t.where(circuit.weights != 0))]


if MAIN:
    circuit = make_planted_circuit()
    print("clean metric  :", round(float(planted_metric(circuit)), 4))
    print("corrupt metric:", round(float(planted_metric(circuit, inputs=circuit.corrupt_inputs)), 4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `exact_edge_ablation_effects` and `integrated_edge_attribution_scores`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Two ways to score an edge.

- **Exact ablation.** Set one edge's mask to 0, rerun, and record how much the metric drops. One forward pass per edge.
- **Edge-gate integrated gradients.** Treat every edge's mask as a gate $g_e \in [0, 1]$ and scale all gates together
  from 0 to 1. An edge's score is its gradient averaged along that line, times the gate's full range (which is 1):

$$\text{IG}_e = \int_0^1 \frac{\partial\, \text{metric}}{\partial g_e}\Big|_{g = \alpha \mathbf{1}} \, d\alpha \approx \frac{1}{n}\sum_{k=0}^{n-1} \frac{\partial\, \text{metric}}{\partial g_e}\Big|_{g = \frac{k + 1/2}{n} \mathbf{1}}.$$

This is the same integrated gradients you met in [8.2], with edges as the inputs. Both functions return a
`(nodes, nodes)` tensor that is zero wherever there is no edge.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def exact_edge_ablation_effects(circuit: PlantedCircuit) -> t.Tensor:
    """Metric drop from removing each edge on its own: effects[s, d] = metric(all) - metric(all but s->d)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    full = float(planted_metric(circuit))
    effects = t.zeros_like(circuit.weights)
    for s, d in edge_list(circuit):
        mask = t.ones_like(circuit.weights)
        mask[s, d] = 0.0
        effects[s, d] = full - float(planted_metric(circuit, edge_mask=mask))
    return effects
    # END SOLUTION


def integrated_edge_attribution_scores(circuit: PlantedCircuit, ig_steps: int = 16) -> t.Tensor:
    """Edge-gate integrated gradients with the midpoint rule over `ig_steps` steps."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    active = (circuit.weights != 0).float()
    scores = t.zeros_like(circuit.weights)
    for k in range(ig_steps):
        gates = (active * (k + 0.5) / ig_steps).requires_grad_(True)
        (grad,) = t.autograd.grad(planted_metric(circuit, edge_mask=gates), gates)
        scores += grad * active
    return scores / ig_steps
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_exact_edge_ablation_effects(exact_edge_ablation_effects, make_planted_circuit)
    tests.test_integrated_edge_attribution_scores(integrated_edge_attribution_scores, make_planted_circuit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For IG, build the gates as `active * alpha`, call `.requires_grad_(True)` on them, and take
`t.autograd.grad(planted_metric(circuit, edge_mask=gates), gates)`. Multiplying by `active` keeps the non-edges at zero.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the planted path contributes 1.716. What exact effect will removing its last edge,
`capital=Paris -> logit`, have? And what IG score will that edge get?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    exact = exact_edge_ablation_effects(circuit)
    ig = integrated_edge_attribution_scores(circuit)
    print(f"{'edge':<52} {'exact':>7} {'IG':>7}")
    for s, d in edge_list(circuit):
        print(f"{circuit.node_names[s] + ' -> ' + circuit.node_names[d]:<52} {exact[s, d]:7.3f} {ig[s, d]:7.3f}")
    print(f"sum over edges: exact {exact.sum():.3f}, IG {ig.sum():.3f}, metric {float(planted_metric(circuit)):.3f}")
    fig = utils.plot_planted_scores(circuit, exact, ig)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_planted_scores.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - why are the two scores so different?</summary>

They answer different questions. Removing any one edge of the planted path removes the whole path, so every edge on it
gets an exact effect of at least 1.716 (the first two edges also carry the shortcut, so they get more). The exact
effects sum to far more than the metric, because each path is counted once per edge.

IG shares each path's contribution equally among its edges: the planted path's 1.716 becomes about 0.43 on each of its
four edges. That's why the IG scores sum to the metric (IG's *completeness* property: 1.990 against 1.993 here, and exactly
in the limit of many steps). The two methods agree on the
*ranking* of the edges here, but not on the units. An attribution graph's edge weights are in IG-like units: each is one
edge's share, not what removing it would do.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Faithful and minimal

A circuit is a set of edges. Two questions about it:

- **Faithfulness:** keep only the circuit's edges. How much of the clean-minus-corrupt gap does the metric keep?
- **Minimality:** is every edge needed? Remove each edge *from the circuit* in turn, and take the smallest fraction of the
  gap that removal costs. A circuit with an edge that does nothing has minimality 0.

The top path is found for you by `top_attribution_path`, a depth-first search that picks the path from source to target
with the largest product of absolute IG scores.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def top_attribution_path(scores: t.Tensor, source: int, target: int) -> list[int]:
    """The source-to-target path with the largest product of |score| (scores[s, d] is the edge s -> d)."""
    best: tuple[float, list[int]] = (0.0, [])

    def search(node: int, path: list[int], product: float):
        nonlocal best
        if node == target:
            best = max(best, (product, path))
            return
        for nxt in t.where(scores[node] != 0)[0].tolist():
            search(nxt, [*path, nxt], product * abs(float(scores[node, nxt])))

    search(source, [source], 1.0)
    return best[1]


def circuit_mask(circuit: PlantedCircuit, edges: Sequence[tuple[int, int]]) -> t.Tensor:
    mask = t.zeros_like(circuit.weights)
    for s, d in edges:
        mask[s, d] = 1.0
    return mask


def faithfulness(circuit: PlantedCircuit, edges: Sequence[tuple[int, int]]) -> float:
    clean, corrupt = float(planted_metric(circuit)), float(planted_metric(circuit, inputs=circuit.corrupt_inputs))
    return (float(planted_metric(circuit, edge_mask=circuit_mask(circuit, edges))) - corrupt) / (clean - corrupt)


if MAIN:
    path = top_attribution_path(ig, 0, 6)
    path_edges = list(zip(path[:-1], path[1:]))
    print("top path:", " -> ".join(circuit.node_names[i] for i in path))
    print("faithfulness of the path:", round(faithfulness(circuit, path_edges), 4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `minimality`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return the smallest, over the circuit's edges, of `(metric(circuit) - metric(circuit without that edge)) / (clean -
corrupt)`. Every metric here is computed with only the named edges switched on (use `circuit_mask`).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def minimality(circuit: PlantedCircuit, edges: Sequence[tuple[int, int]]) -> float:
    """Smallest fraction of the clean-corrupt gap lost by removing one edge from the circuit."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    clean, corrupt = float(planted_metric(circuit)), float(planted_metric(circuit, inputs=circuit.corrupt_inputs))
    kept = float(planted_metric(circuit, edge_mask=circuit_mask(circuit, edges)))
    drops = []
    for edge in edges:
        rest = [e for e in edges if e != edge]
        drops.append(kept - float(planted_metric(circuit, edge_mask=circuit_mask(circuit, rest))))
    return min(drops) / (clean - corrupt)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_minimality(minimality, faithfulness, make_planted_circuit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** for the four-edge path, will minimality be above, below or equal to its faithfulness? What
if you add the edge `France -> syntax-router`, which leads nowhere without `syntax-router -> style-cleanup`?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    padded = [*path_edges, (0, 4)]
    for name, edges in [("top path", path_edges), ("top path + France -> syntax-router", padded)]:
        print(f"{name:<36} faithfulness {faithfulness(circuit, edges):.3f}   minimality {minimality(circuit, edges):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this?</summary>

For a chain, the two numbers are equal (0.861): the path is the only route its edges carry, so removing any one of them
removes all of it. Add a dead-end edge and faithfulness doesn't move, because the edge carries nothing, but minimality
drops to 0. Faithfulness can't see padding; minimality can. That's why a circuit report needs both.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Exact ablation charges every edge on a path for the whole path. Integrated gradients splits the path among its edges,
  so its scores add up to the metric. An attribution graph's edges are shares, not removal effects.
- Faithfulness asks whether a circuit is enough, and can't see padding. Minimality asks whether every edge is needed.
- Here the graph *was* the model, so nothing it said could be wrong. That's about to change.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ A real graph
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The local replacement model

On the planted graph, nodes and edges were given. On GPT-2 we have to make them. The recipe from [1.4.2] and Ameisen et
al. (2025) has three steps, and each one buys linearity.

1. **Replace each MLP with its transcoder** ([6.4]). The transcoder's active features become the graph's nodes. Whatever
   the transcoder gets wrong, `mlp_out - transcoder_out`, becomes an **error node** at that layer and position, held
   fixed at its value on this prompt. With error nodes added back, the replacement reproduces the model's output on this
   prompt exactly.
2. **Freeze the attention patterns** at their values on this prompt. With fixed patterns, attention is a linear map
   from earlier residual streams to later ones.
3. **Freeze the LayerNorm scales.** Normalising by a fixed number is linear too.

Now everything between one feature's activation and another feature's pre-activation is linear. The **edge** from
feature $s$ to feature $d$ is $a_s \cdot \partial z_d / \partial a_s$: the source's activation times the gradient of the
target's pre-activation through the frozen model, with every other feature held at its value. One backward pass per
target node gives a whole row of the adjacency matrix, and we batch many targets into one pass.

The metric node works the same way. For the greater-than prompt it is the mean logit of the years after `32` minus the
mean logit of the years up to and including `32`. [8.1] splits the years in the same place but compares *probabilities*,
P(year > 32) − P(year ≤ 32). We use logits because, with the last LayerNorm frozen, a logit is linear in what each node
writes, so the metric's edges are exact. A probability goes through a softmax, and no set of edges adds up to it. The two
metrics have different units, so don't compare numbers between the lessons.

`build_replacement_graph` does all of this and is given: read it once, it's the heart of the method. The graph's columns
are the features, then the error nodes (one per layer and position), then the embeddings (one per position). Its rows are
the features, then the metric.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class Graph:
    tokens: t.Tensor  # (1, positions)
    token_strs: list[str]
    feat_layer: t.Tensor  # (N,) layer of each active feature
    feat_pos: t.Tensor  # (N,) token position
    feat_id: t.Tensor  # (N,) index into that layer's transcoder
    feat_act: t.Tensor  # (N,) activation on this prompt
    adjacency: t.Tensor  # (N + 1, N + layers * positions + positions); row N is the metric
    n_layers: int
    n_pos: int
    metric_value: float

    @property
    def n_feat(self) -> int:
        return len(self.feat_act)

    @property
    def n_err(self) -> int:
        return self.n_layers * self.n_pos


def run_transcoders(model, transcoders: list[Transcoder], tokens: t.Tensor):
    """One clean forward pass: the cache, each layer's feature activations (positions, features), and error vectors."""

    def wanted(name: str) -> bool:
        return name.endswith(("hook_pattern", "hook_scale", "ln2.hook_normalized", "hook_mlp_out"))

    with t.no_grad():  # not inference_mode: these tensors feed the backward passes in build_replacement_graph
        _, cache = model.run_with_cache(tokens, names_filter=wanted)
        acts, errors = [], []
        for layer, tc in enumerate(transcoders):
            x = cache[f"blocks.{layer}.ln2.hook_normalized"][0]
            a = F.relu(x @ tc.W_enc + tc.b_enc)
            a[0] = 0.0  # the transcoders were not trained on the BOS position: its MLP output is all error
            recon = a @ tc.W_dec + tc.b_dec
            recon[0] = 0.0
            acts.append(a)
            errors.append(cache[f"blocks.{layer}.hook_mlp_out"][0] - recon)
    return cache, acts, t.stack(errors)


def build_replacement_graph(
    model, transcoders: list[Transcoder], tokens: t.Tensor, metric_fn: Callable, batch_size: int = 256
) -> Graph:
    """Direct-effect adjacency of the local replacement model (frozen attention and LayerNorm, fixed error nodes)."""
    L, P = model.cfg.n_layers, tokens.shape[-1]
    cache, acts, errors = run_transcoders(model, transcoders, tokens)
    active = [a.nonzero() for a in acts]  # per layer: (n_l, 2) rows of (position, feature)
    feat_layer = t.cat([t.full((len(z),), layer, device=tokens.device) for layer, z in enumerate(active)])
    feat_pos = t.cat([z[:, 0] for z in active])
    feat_id = t.cat([z[:, 1] for z in active])
    feat_act = t.cat([acts[layer][z[:, 0], z[:, 1]] for layer, z in enumerate(active)])
    embed = (model.W_E[tokens[0]] + model.W_pos[:P]).detach()
    # Per layer: which position each active feature sits at (one-hot), and its decoder row.
    onehots = [F.one_hot(z[:, 0], P).float() for z in active]
    decoders = [tc.W_dec[z[:, 1]] for tc, z in zip(transcoders, active)]
    targets = list(range(len(feat_act))) + ["metric"]
    rows = []
    for start in range(0, len(targets), batch_size):
        chunk = targets[start : start + batch_size]
        B = len(chunk)
        with t.enable_grad():
            # One copy of the prompt per target node. The leaves are scalars that multiply fixed vectors, so a leaf's
            # gradient times its value is that node's direct contribution to the copy's target.
            feat_leaves = [acts[l][z[:, 0], z[:, 1]].expand(B, -1).clone().requires_grad_(True) for l, z in enumerate(active)]
            err_leaves = t.ones(B, L, P, device=tokens.device, requires_grad=True)
            emb_leaves = t.ones(B, P, device=tokens.device, requires_grad=True)
            captured = {}

            def frozen(act, hook):
                return cache[hook.name].expand(B, *cache[hook.name].shape[1:])

            def embed_hook(act, hook):
                return emb_leaves[..., None] * embed

            def replace_mlp(act, hook):
                layer, tc = hook.layer(), transcoders[hook.layer()]
                out = err_leaves[:, layer, :, None] * errors[layer]
                # (batch, features, positions) @ decoder rows: each feature writes its decoder row at its position
                placed = (feat_leaves[layer][:, :, None] * onehots[layer]).transpose(1, 2)
                out = out + placed @ decoders[layer]
                bias = tc.b_dec.expand(P, -1).clone()
                bias[0] = 0.0
                return out + bias

            def capture(act, hook):
                captured[hook.layer()] = act
                return act

            hooks = [("hook_embed", embed_hook), ("hook_pos_embed", lambda act, hook: t.zeros_like(act))]
            for layer in range(L):
                hooks += [
                    (f"blocks.{layer}.attn.hook_pattern", frozen),
                    (f"blocks.{layer}.ln1.hook_scale", frozen),
                    (f"blocks.{layer}.ln2.hook_scale", frozen),
                    (f"blocks.{layer}.ln2.hook_normalized", capture),
                    (f"blocks.{layer}.hook_mlp_out", replace_mlp),
                ]
            hooks.append(("ln_final.hook_scale", frozen))
            logits = model.run_with_hooks(tokens.expand(B, -1), fwd_hooks=hooks)
            values = []
            for b, target in enumerate(chunk):
                if target == "metric":
                    values.append(metric_fn(logits[b : b + 1]).squeeze())
                else:
                    layer, pos, f = feat_layer[target].item(), feat_pos[target].item(), feat_id[target].item()
                    values.append(captured[layer][b, pos] @ transcoders[layer].W_enc[:, f])
            leaves = [*feat_leaves, err_leaves, emb_leaves]
            grads = t.autograd.grad(t.stack(values).sum(), leaves, allow_unused=True)
        grads = [t.zeros_like(leaf) if g is None else g for g, leaf in zip(grads, leaves)]
        feature_cols = t.cat([g * leaf.detach() for g, leaf in zip(grads[:L], feat_leaves)], dim=1)
        rows.append(t.cat([feature_cols, grads[L].flatten(1), grads[L + 1]], dim=1))
    with t.no_grad():
        metric_value = float(metric_fn(model(tokens)))
    token_strs = [model.tokenizer.decode(tok) for tok in tokens[0]]
    return Graph(tokens, token_strs, feat_layer, feat_pos, feat_id, feat_act, t.cat(rows), L, P, metric_value)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the prompt has 13 tokens and GPT-2 has 12 layers. Roughly how many transcoder features will
be active?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        gpt2 = utils.load_gpt2(device)
        transcoders = utils.load_transcoders(device)
        YEARS = t.tensor([gpt2.to_single_token(f"{y:02d}") for y in range(100)], device=device)

        def greater_than_metric(logits: t.Tensor, yy: int = 32) -> t.Tensor:
            year_logits = logits[:, -1, YEARS]
            return year_logits[:, yy + 1 :].mean(-1) - year_logits[:, : yy + 1].mean(-1)

        def logit_diff_metric(answer: str, foil: str) -> Callable:
            a, b = gpt2.to_single_token(answer), gpt2.to_single_token(foil)
            return lambda logits: logits[:, -1, a] - logits[:, -1, b]

        gt_tokens = gpt2.to_tokens("The war lasted from the year 1732 to the year 17")
        start = time.time()
        gt_graph = build_replacement_graph(gpt2, transcoders, gt_tokens, greater_than_metric)
        print(f"{gt_graph.n_feat} active features, adjacency {tuple(gt_graph.adjacency.shape)}, {time.time() - start:.1f} s")
        print(f"metric on the real model: {gt_graph.metric_value:.3f}")
        print(f"sum of the metric's direct edges: {gt_graph.adjacency[-1].sum():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - why don't the direct edges sum to the metric?</summary>

The metric's row holds the direct contribution of every feature, error node and embedding. What's missing is the
constant terms the graph doesn't treat as nodes: the attention output biases, the transcoder decoder biases and the
unembedding. They add the same amount whatever the features do, so they don't change any prediction we make below,
which are all *differences*.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Influence and pruning

Thousands of features, each with an edge to most later features: far too many to read. The pruning in [1.4.2] keeps the
nodes that matter most to the output, counting *indirect* routes too.

Normalise the graph first: take absolute values and divide each row by its sum, so each target splits one unit of
"credit" among its sources. The adjacency matrix isn't square: it has $N$ feature rows and one metric row, but
$N + E$ columns, where $E$ counts the error nodes and embeddings. So name three pieces of the normalised matrix:

- $m$, the metric row, with $N + E$ entries, and $m_F$, its first $N$ entries (the features);
- $R$, the $N$ feature rows, of shape $N \times (N + E)$;
- $F$, the first $N$ columns of $R$: the square, feature-to-feature part.

A node's **influence** on the metric is the credit that reaches it along every path. Credit leaves the metric, passes
through any number of features, and lands on a column:

$$\text{influence} = m + m_F R + m_F F R + m_F F^2 R + \dots$$

Only $F$ is ever raised to a power, because only features pass credit on; error nodes and embeddings have no row, so
credit stops there. The graph is a DAG through 12 layers, so the series ends after at most 12 terms.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `node_influence` and `prune_graph`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

`node_influence` returns one number per column (features, error nodes, embeddings). `prune_graph` keeps the
features with the largest influence until their cumulative share of all *feature* influence first reaches `node_frac`,
and returns their indices sorted.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def node_influence(graph: Graph) -> t.Tensor:
    """Total influence of each column node on the metric, on the abs-normalised graph."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    A = graph.adjacency.abs()
    A = A / A.sum(dim=1, keepdim=True).clamp_min(1e-12)
    n = graph.n_feat
    step = A[-1].clone()
    total = step.clone()
    for _ in range(graph.n_layers + 1):
        step = step[:n] @ A[:n]
        total += step
    return total
    # END SOLUTION


def prune_graph(graph: Graph, node_frac: float = 0.8) -> t.Tensor:
    """Indices of the most influential features, covering `node_frac` of the total feature influence."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    influence = node_influence(graph)[: graph.n_feat]
    order = influence.argsort(descending=True)
    cumulative = influence[order].cumsum(0) / influence.sum()
    n_keep = int((cumulative < node_frac).sum()) + 1
    return order[:n_keep].sort().values
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_node_influence(node_influence, Graph)
    tests.test_prune_graph(prune_graph, Graph)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Keep a vector `step` of length "all columns", starting at $m$. Only its first `n_feat` entries can pass credit back, so
the next step is `step[:n_feat] @ R`, where `R = A_hat[:n_feat]`. Add every step to a running total.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `error_node_share` and `group_supernodes`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`error_node_share` is the error nodes' share of the influence that lands on the graph's leaves and kept features:
`error / (error + kept features + embeddings)`. A large share means the transcoders miss much of what matters here, and
the graph can't explain it.

A **supernode** groups features we want to treat as one unit. [1.4.2] groups them by hand, by meaning. Here we use a
rule anyone can rerun: all kept features at the same layer and token position. `group_supernodes` returns a dict from
`(layer, position)` to the list of feature indices in that group, sorted by key.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def error_node_share(graph: Graph, keep: t.Tensor) -> float:
    """Error nodes' share of the influence on error nodes, embeddings and the kept features."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    influence = node_influence(graph)
    n, n_err = graph.n_feat, graph.n_err
    error = influence[n : n + n_err].sum()
    embeddings = influence[n + n_err :].sum()
    return float(error / (error + influence[keep].sum() + embeddings))
    # END SOLUTION


def group_supernodes(graph: Graph, keep: t.Tensor) -> dict[tuple[int, int], list[int]]:
    """Kept features grouped by (layer, position), keys sorted."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    groups: dict[tuple[int, int], list[int]] = {}
    for i in keep.tolist():
        groups.setdefault((int(graph.feat_layer[i]), int(graph.feat_pos[i])), []).append(i)
    return dict(sorted(groups.items()))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_error_node_share(error_node_share, Graph)
    tests.test_group_supernodes(group_supernodes, Graph)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        gt_keep = prune_graph(gt_graph, 0.8)
        gt_groups = group_supernodes(gt_graph, gt_keep)
        print(f"kept {len(gt_keep)} of {gt_graph.n_feat} features in {len(gt_groups)} supernodes")
        print(f"error-node share: {error_node_share(gt_graph, gt_keep):.3f}")
        leaves = node_influence(gt_graph)[gt_graph.n_feat :]  # error nodes, then embeddings
        print(f"error nodes' share of the leaves alone: {leaves[: gt_graph.n_err].sum() / leaves.sum():.3f}")
        by_layer = t.bincount(gt_graph.feat_layer[gt_keep], minlength=12).tolist()
        print("kept features per layer:", by_layer)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - is that error share large?</summary>

It depends on what you divide by. Credit doesn't stop at a feature: it passes through on its way to a leaf. So the first
number counts credit at the kept features and then again at the leaves, which makes the error nodes' 21% look small.
Follow every path to its end instead, and **47%** of the credit ends at an error node. (One minus this number is what
Ameisen et al. call a graph's *replacement score*.)

So almost half of what this graph traces goes back to something the transcoders get wrong. That's why every graph in this
lesson keeps its error nodes: drop them, and the graph would claim that the features explain more than they do.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A replacement model swaps each MLP for its transcoder plus a fixed error, and freezes attention patterns and LayerNorm
  scales. That makes every path between features linear, so one gradient per node gives the whole graph.
- Influence follows credit along every path, not only direct edges. 539 of 7104 features cover 80% of it here.
- Almost half of the credit that reaches the leaves ends at error nodes: the part of the MLPs that the features don't
  explain.
- Every number in the graph describes the replacement model. Part 3 asks what it says about GPT-2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Do paths predict interventions?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The graph's prediction

Inside the replacement model, removing a feature sets $a_s$ to 0. An edge $A_{ds} = a_s\, \partial z_d / \partial a_s$
says the target's pre-activation then moves by $-A_{ds}$. If the target is itself in the graph and stays active, its
activation moves by the same amount, and that change flows on to the features after it. Track it as the *relative*
change $r_s = \Delta a_s / a_s$:

- for a removed feature, $r_s = -1$;
- for any other kept feature, layer by layer, $r_d = \big(\sum_s A_{ds}\, r_s\big) / a_d$;
- the metric changes by $\sum_s A_{\text{metric},s}\, r_s$.

That's the graph's quantitative claim. Features outside the pruned graph, error nodes and embeddings stay fixed, and
every ReLU is assumed to stay in its linear region.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `predicted_effect`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Return the predicted change in the metric when the features in `remove` are set to zero. Propagate through the kept
features in layer order. With `propagate=False`, return the direct-only prediction instead: the removed features' own
edges to the metric, with nothing passed on. That's the control for "do the edges between features matter?".
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def predicted_effect(graph: Graph, keep: t.Tensor, remove: Sequence[int], propagate: bool = True) -> float:
    """Linear-graph prediction of the metric change when the features `remove` are zeroed."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = graph.n_feat
    A = graph.adjacency
    removed = t.zeros(n, dtype=t.bool, device=A.device)
    removed[t.as_tensor(list(remove), dtype=t.long, device=A.device)] = True
    r = t.zeros(n, device=A.device)
    r[removed] = -1.0
    if propagate:
        in_graph = t.zeros(n, dtype=t.bool, device=A.device)
        in_graph[keep] = True
        for layer in range(graph.n_layers):
            idx = ((graph.feat_layer == layer) & in_graph & ~removed).nonzero().squeeze(-1)
            if len(idx):
                r[idx] = (A[idx, :n] @ r) / graph.feat_act[idx]
    return float(A[-1, :n] @ r)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_predicted_effect(predicted_effect, Graph)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Keep `r` as a length-`n_feat` vector, zero except at the removed features. For each layer in order, select the kept,
not-removed features of that layer, and set their `r` to `(A[idx, :n_feat] @ r) / feat_act[idx]`. Same-layer features
never feed each other, so one pass per layer is enough.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Ask GPT-2

What would prove the graph wrong? An intervention whose result it has to predict, on the model it claims to describe.

There's a trap here. The replacement model is right there, it takes feature removals directly, and with the error nodes
in place it gives exactly GPT-2's output on this prompt. But it is still a different model: every MLP in it is a
transcoder plus a constant. Matching GPT-2 on one input says nothing about matching how GPT-2 *reacts* when you change
something. Testing the graph there would compare it with a relative of itself.

So leave every weight of GPT-2 alone. A feature's whole contribution to the model is the vector it writes into the
residual stream at its layer and position, $a_s \mathbf{d}_s$ (activation times decoder row). To remove it, let the real
MLP compute its output and subtract that vector. Everything downstream is then GPT-2's own: attention, LayerNorm and
MLPs all react as they really do.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `real_effect`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Return one metric change per set in `remove_sets`: the metric after the intervention minus the metric on the clean run,
shape `(len(remove_sets),)`. Run all the sets as one batch, copy `b` of the prompt getting set `b`.

- For each feature in set `b`, subtract `feat_act * W_dec[feat_id]` from `blocks.{layer}.hook_mlp_out`, at that feature's
  token position, in copy `b` only.
- `dose` scales what is subtracted: 1 removes the features, 0.02 removes 2% of them, and −1 doubles them. It's one number
  for all sets, or a list with one number per set.
- `freeze` is a tuple of hook-name endings to hold at their clean values. `freeze=("hook_pattern",)` holds every
  attention pattern still, and `freeze=("hook_pattern", "hook_scale")` holds the LayerNorm scales too.

`run_transcoders(model, transcoders, tokens)` returns a cache that already holds every pattern and scale.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def real_effect(
    model,
    transcoders: list[Transcoder],
    graph: Graph,
    remove_sets: Sequence[Sequence[int]],
    metric_fn: Callable,
    freeze: tuple[str, ...] = (),
    dose: float | Sequence[float] = 1.0,
) -> t.Tensor:
    """Metric change in the model itself when each set's decoder writes are subtracted from its MLP outputs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    device = graph.tokens.device
    cache, _, _ = run_transcoders(model, transcoders, graph.tokens)
    B = len(remove_sets)
    doses = t.as_tensor(dose, dtype=t.float32, device=device).expand(B)
    writes = t.zeros(graph.n_layers, B, graph.n_pos, model.cfg.d_model, device=device)
    for b, features in enumerate(remove_sets):
        for i in features:
            layer, pos = int(graph.feat_layer[i]), int(graph.feat_pos[i])
            writes[layer, b, pos] += doses[b] * graph.feat_act[i] * transcoders[layer].W_dec[graph.feat_id[i]]

    def subtract_writes(act, hook):
        return act - writes[hook.layer()]

    def hold_clean(act, hook):
        return cache[hook.name].expand_as(act)

    hooks = [(f"blocks.{layer}.hook_mlp_out", subtract_writes) for layer in range(graph.n_layers)]
    hooks += [(name, hold_clean) for name in cache if name.endswith(tuple(freeze))]
    with t.no_grad():
        clean = metric_fn(model(graph.tokens))
        changed = metric_fn(model.run_with_hooks(graph.tokens.expand(B, -1), fwd_hooks=hooks))
    return changed - clean
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_real_effect(real_effect, Graph, Transcoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1</summary>

Build one tensor of shape `(layers, sets, positions, d_model)` holding everything to subtract. Then a single hook,
`act - writes[hook.layer()]`, works for every layer.
</details>

<details>
<summary>Hint 2 - freezing</summary>

Loop over the names in the cache, keep those with `name.endswith(tuple(freeze))`, and hook each one with a function
that returns `cache[hook.name].expand_as(act)`. `"...".endswith(())` is `False`, so `freeze=()` adds no hooks.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Try it on the two supernodes from the introduction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

ATTENTION, LAYERNORM = "hook_pattern", "hook_scale"

if MAIN:
    if RUN_GPT2:
        year_pos, last_pos = 8, gt_graph.n_pos - 1
        for key in [(0, year_pos), (8, last_pos)]:
            features = gt_groups[key]
            effect = real_effect(gpt2, transcoders, gt_graph, [features], greater_than_metric).item()
            print(f"layer {key[0]} on {gt_graph.token_strs[key[1]]!r} ({len(features)} features): "
                  f"graph says {predicted_effect(gt_graph, gt_keep, features):+.2f}, GPT-2 says {effect:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer 0 on '32' (12 features): graph says -4.64, GPT-2 says -0.35
layer 8 on ' 17' (35 features): graph says -1.71, GPT-2 says -2.16</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Did the graph find features that matter?

Before asking whether the predictions are *right*, ask something easier: do the graph's supernodes matter more than
features it threw away? The usual control is a random set of the same number of features from the same layer. It's too
easy, for two reasons:

- its features are spread over the prompt, while a supernode sits on one token, often the one that decides the answer;
- the features a graph keeps are the most active ones, so a supernode pushes much harder on the residual stream. Almost
  anything beats a control that barely pushes.

Fix both. First take the nearest features you can find at the same site, then make them push equally hard.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `matched_control`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

For each supernode, pick a control set of the same size from the active features at the **same layer and the same token
position** that aren't in the supernode. Go through the supernode's features from the largest activation to the smallest,
and give each one the unused candidate whose activation is nearest. If a site has too few candidates, its control is
`None`: a smaller set isn't a match. Return a dict with the same keys as `groups`.

These are the nearest *available* features, not equal ones: the graph has often taken the most active features at the site
already. We'll print how large the difference is.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def matched_control(graph: Graph, groups: dict[tuple[int, int], list[int]]) -> dict[tuple[int, int], list[int] | None]:
    """For each supernode, the same number of other features at its site, as close in activation as are available."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    act = graph.feat_act.tolist()
    controls: dict[tuple[int, int], list[int] | None] = {}
    for (layer, pos), features in groups.items():
        at_site = (graph.feat_layer == layer) & (graph.feat_pos == pos)
        candidates = sorted(set(at_site.nonzero().squeeze(-1).tolist()) - set(features))
        if len(candidates) < len(features):
            controls[(layer, pos)] = None
            continue
        chosen = []
        for i in sorted(features, key=lambda i: -act[i]):
            nearest = min(candidates, key=lambda j: abs(act[j] - act[i]))
            candidates.remove(nearest)
            chosen.append(nearest)
        controls[(layer, pos)] = chosen
    return controls
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_matched_control(matched_control, Graph)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The features left over at a site are the weaker ones, so even the nearest ones push less than the supernode does. Your
`dose` argument fixes that: scale each control so that its total write is exactly as long as its supernode's. The code
below runs three controls on the supernodes that have one, from the loosest to the strictest.

**Make a prediction first:** supernodes move the metric 30 times (greater-than) and 17 times (Tokyo) as much as random
features from anywhere in the layer. How much of that factor is left when the control sits at the same site and pushes equally hard?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def write_norm(transcoders: list[Transcoder], graph: Graph, features: list[int]) -> float:
    """Length of the vector that one site's features write into the residual stream together."""
    decoder = transcoders[int(graph.feat_layer[features[0]])].W_dec
    return float((graph.feat_act[features] @ decoder[graph.feat_id[features]]).norm())


def control_ladder(model, transcoders, graph: Graph, keep: t.Tensor, metric_fn: Callable, seed: int = 0) -> dict[str, t.Tensor]:
    """|metric change| of every supernode that has a control at its site, and of three controls for each of them."""
    groups = group_supernodes(graph, keep)
    matched = {key: control for key, control in matched_control(graph, groups).items() if control is not None}
    gen = t.Generator().manual_seed(seed)
    anywhere = []
    for layer, pos in matched:
        pool = sorted(set((graph.feat_layer == layer).nonzero().squeeze(-1).tolist()) - set(keep.tolist()))
        anywhere.append([pool[i] for i in t.randperm(len(pool), generator=gen)[: len(groups[(layer, pos)])].tolist()])
    supernodes, controls = [groups[key] for key in matched], list(matched.values())
    same_push = [
        write_norm(transcoders, graph, s) / write_norm(transcoders, graph, c) for s, c in zip(supernodes, controls)
    ]
    run = lambda sets, dose=1.0: real_effect(model, transcoders, graph, sets, metric_fn, dose=dose).abs().cpu()
    return {
        "graph supernode": run(supernodes),
        "random, same layer": run(anywhere),
        "same site, nearest activation": run(controls),
        "same site, equal push": run(controls, same_push),
    }


def bootstrap_ratio(x: t.Tensor, y: t.Tensor, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """mean(x) / mean(y) with a 95% interval, resampling supernodes (the same ones in x and y)."""
    idx = t.randint(len(x), (n_boot, len(x)), generator=t.Generator().manual_seed(seed))
    lo, hi = t.quantile(x[idx].mean(1) / y[idx].mean(1), t.tensor([0.025, 0.975])).tolist()
    return float(x.mean() / y.mean()), lo, hi


if MAIN:
    if RUN_GPT2:
        yen_metric = logit_diff_metric(" yen", " dollar")
        yen_tokens = gpt2.to_tokens("Fact: the currency used in the country whose capital is Tokyo is the")
        yen_graph = build_replacement_graph(gpt2, transcoders, yen_tokens, yen_metric)
        yen_keep = prune_graph(yen_graph, 0.8)
        tasks = {
            "greater-than (1732 -> 17__)": (gt_graph, gt_keep, greater_than_metric),
            "currency (Tokyo -> yen)": (yen_graph, yen_keep, yen_metric),
        }
        ladders = {name: control_ladder(gpt2, transcoders, *task) for name, task in tasks.items()}
        for name, (graph, keep, _) in tasks.items():
            ladder = ladders[name]
            supernode = ladder["graph supernode"]
            groups = group_supernodes(graph, keep)
            print(f"{name}: {len(supernode)} of {len(groups)} supernodes have a control at their site")
            total = lambda features: float(graph.feat_act[features].sum())
            balance = t.tensor([total(groups[k]) / total(c) for k, c in matched_control(graph, groups).items() if c is not None])
            print(f"  total activation, supernode / nearest control: median {balance.median():.1f}, largest {balance.max():.1f}")
            for control, effects in list(ladder.items())[1:]:
                ratio, lo, hi = bootstrap_ratio(supernode, effects)
                print(f"  supernodes move the metric {ratio:5.1f} times as much as '{control}'  [{lo:.1f}, {hi:.1f}]")
        fig = utils.plot_control_ladder(ladders)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_control_ladder.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than (1732 -&gt; 17__): 71 of 83 supernodes have a matched control
  supernodes move the metric  30.3 times as much as 'random, same layer'  [16.1, 52.5]
  supernodes move the metric   6.4 times as much as 'same site, nearest activation'  [3.7, 10.9]
  supernodes move the metric   1.5 times as much as 'same site, equal push'  [0.9, 2.4]
currency (Tokyo -&gt; yen): 94 of 108 supernodes have a matched control
  supernodes move the metric  17.2 times as much as 'random, same layer'  [10.3, 27.9]
  supernodes move the metric   6.8 times as much as 'same site, nearest activation'  [4.7, 9.7]
  supernodes move the metric   2.1 times as much as 'same site, equal push'  [1.4, 2.9]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Against random features from the layer, supernodes look 30 times stronger on greater-than and 17 times on Tokyo. Take the
nearest features at the same site instead, and that falls to 6 or 7 times. "Nearest" isn't near, though: the graph took
the strongest features, and a supernode's total activation is typically 3.2 times its control's on greater-than, and once
22.8 times. So that comparison is still unfair. Let the control push equally hard and the advantage falls to 1.5 on
greater-than, with an interval of 0.9 to 2.4 that includes 1 (no advantage), and to 2.1 on Tokyo, 1.4 to 2.9.

So most of the headline number was the size of the push. That isn't worthless: finding the features that push hardest is
part of what influence is for. But "30 times more than random" doesn't show that the graph found the right *directions*.
Only the last bar can, and it does so modestly, on one prompt out of two.

A few supernodes aren't in the bars, because the graph kept so much of their site that too few features were left to
match, ` Tokyo` at layer 0 among them. And nothing here says whether the graph's *numbers* are right. That's next.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What the graph held still

The second prompt, *"Fact: the currency used in the country whose capital is Tokyo is the"*, has ` yen` as GPT-2's top
answer, and the metric is the logit of ` yen` minus ` dollar`. (The model might go from Tokyo to Japan to the yen, or it
might tie ` Tokyo` and ` currency` to ` yen` directly. Nothing in this lesson tells the two apart.)

Now for the real test: does each supernode's prediction match what GPT-2 does? Every prediction was made with the
attention patterns frozen. The graph has edges for what a feature adds to the *values* that attention moves, and none
for where attention *looks*. If removing a feature sends a later head's attention somewhere else, that happens outside
the graph.

`real_effect` can take that away. Measure every supernode twice:

- **attention free**: GPT-2 as it is;
- **attention frozen**: every pattern held at its clean value, exactly as the graph assumes.

If the graph describes its own simplified world well, freezing attention should bring GPT-2 closer to it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `agreement_shift`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

How much does freezing attention change the agreement, and could that be down to a few lucky supernodes? Return
`(r_free, r_frozen, (lo, hi))`: the correlation of the predictions with each measurement, and a 95% bootstrap interval
for the **difference** `r_frozen - r_free`.

Resample *supernodes* with replacement. In each resample use the same supernodes for both correlations, because the two
measurements belong to the same supernode: what makes one hard to predict usually does so in both. `pearson` is given,
and works on the last dimension, so you can compute all the resamples at once.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pearson(x: t.Tensor, y: t.Tensor) -> t.Tensor:
    """Correlation of x and y along the last dimension."""
    x, y = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    return (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1))


def slope(predicted: t.Tensor, measured: t.Tensor) -> float:
    """Measured effect per unit of predicted effect (least squares through the origin): 1 means the right size."""
    return float((predicted * measured).sum() / (predicted**2).sum())


def agreement_shift(
    predicted: t.Tensor, free: t.Tensor, frozen: t.Tensor, n_boot: int = 4000, seed: int = 0
) -> tuple[float, float, tuple[float, float]]:
    """Correlation with each measurement, and a paired 95% bootstrap interval for r_frozen - r_free."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = len(predicted)
    idx = t.randint(n, (n_boot, n), generator=t.Generator().manual_seed(seed))
    shift = pearson(predicted[idx], frozen[idx]) - pearson(predicted[idx], free[idx])
    lo, hi = t.quantile(shift, t.tensor([0.025, 0.975])).tolist()
    return float(pearson(predicted, free)), float(pearson(predicted, frozen)), (lo, hi)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_agreement_shift(agreement_shift)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Correlation can't see size: predictions ten times too large still give r = 1. So the table also prints `slope` and the mean
distance between prediction and measurement.

**Make a prediction first:** on which of the two prompts will freezing attention bring GPT-2 closer to the graph: both,
neither, or only one? If only one, which?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_graph_test(model, transcoders, graph: Graph, keep: t.Tensor, metric_fn: Callable) -> dict:
    """Every supernode's predicted effect, and its effect in the model with attention free and frozen."""
    groups = group_supernodes(graph, keep)
    sets = list(groups.values())
    predict = lambda propagate: t.tensor([predicted_effect(graph, keep, s, propagate) for s in sets])
    return {
        "keys": list(groups),
        "token_strs": graph.token_strs,
        "predicted": predict(True),
        "direct": predict(False),
        "free": real_effect(model, transcoders, graph, sets, metric_fn).cpu(),
        "frozen": real_effect(model, transcoders, graph, sets, metric_fn, freeze=(ATTENTION,)).cpu(),
    }


if MAIN:
    if RUN_GPT2:
        results = {name: run_graph_test(gpt2, transcoders, *task) for name, task in tasks.items()}
        for name, res in results.items():
            r_free, r_frozen, (lo, hi) = agreement_shift(res["predicted"], res["free"], res["frozen"])
            res.update(r_free=r_free, r_frozen=r_frozen, ci=(lo, hi))
            print(f"\n{name}: {len(res['keys'])} supernodes")
            print(f"  r(predicted, measured): attention free {r_free:+.2f}, frozen {r_frozen:+.2f}, "
                  f"shift {r_frozen - r_free:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            miss = {k: float((res[k] - res["predicted"]).abs().mean()) for k in ["free", "frozen"]}
            print(f"  mean |measured - predicted|: free {miss['free']:.3f}, frozen {miss['frozen']:.3f}    "
                  f"slope: free {slope(res['predicted'], res['free']):.2f}, frozen {slope(res['predicted'], res['frozen']):.2f}")
            print(f"  without feature-to-feature edges: r free {pearson(res['direct'], res['free']):+.2f}, "
                  f"frozen {pearson(res['direct'], res['frozen']):+.2f}")
            print(f"  {'biggest changes':<26}{'predicted':>10}{'free':>8}{'frozen':>8}")
            for i in (res["frozen"] - res["free"]).abs().argsort(descending=True)[:5].tolist():
                layer, pos = res["keys"][i]
                print(f"  layer {layer:>2}, {res['token_strs'][pos]!r:<11} pos {pos:>2} {res['predicted'][i]:+9.2f} "
                      f"{res['free'][i]:+7.2f} {res['frozen'][i]:+7.2f}")
        fig = utils.plot_paired_arrows(results)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_signature_result.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than (1732 -&gt; 17__): 83 supernodes
  r(predicted, measured): attention free +0.54, frozen -0.04, shift -0.58 [-1.14, +0.02]
  mean |measured - predicted|: free 0.238, frozen 0.301    slope: free 0.33, frozen -0.00
  without feature-to-feature edges: r free +0.39, frozen +0.34
  biggest changes            predicted    free  frozen
  layer  0, ' 17'       pos 12     -2.73   -0.72   +2.19
  layer  0, ' 17'       pos  7     -1.72   -1.85   -0.25
  layer  0, '32'        pos  8     -4.64   -0.35   +0.55
  layer  0, ' year'     pos  6     -0.54   -0.82   -0.27
  layer  0, 'The'       pos  1     +0.18   +0.18   -0.20

currency (Tokyo -&gt; yen): 108 supernodes
  r(predicted, measured): attention free +0.29, frozen +0.75, shift +0.46 [+0.09, +0.67]
  mean |measured - predicted|: free 0.240, frozen 0.173    slope: free 0.10, frozen 0.26
  without feature-to-feature edges: r free +0.42, frozen +0.84
  biggest changes            predicted    free  frozen
  layer  0, ' is'       pos 13     +0.13   -1.38   +0.66
  layer  0, ' Tokyo'    pos 12     -7.29   -0.28   -1.54
  layer  0, ' capital'  pos 10     +0.35   -0.66   +0.12
  layer  7, ' the'      pos 14     -0.07   -0.54   +0.04
  layer  7, ' Tokyo'    pos 12     -1.17   -0.27   -0.73</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Each row is a supernode. The diamond is the graph's prediction, the circle is GPT-2 as it is, and the arrow shows where
the effect goes when attention is frozen. Only one prompt does what the graph's assumptions suggest.

**On Tokyo, the arrows fly towards the diamonds.** The correlation rises from 0.29 to 0.75, the interval for the shift
excludes 0, and the average miss shrinks. Look at layer 0 on ` is` in the table: the graph says removing it does almost
nothing (+0.13), and GPT-2 loses 1.38. Freeze attention and the loss is gone (+0.66). It depended on later heads looking
somewhere else, which the graph has no edge for. The order is now about right, but the size isn't: the slope of 0.26 says
GPT-2 reacts about a quarter as strongly as predicted.

**On greater-than, they fly away.** The layer-0 features on the last ` 17` were predicted at −2.73 and measured at −0.72:
too small, but the right sign. Freeze attention, and the effect jumps to **+2.19**, on the far side of zero. The
correlation falls from 0.54 to −0.04 and the average miss grows. The interval for the shift just reaches 0, a sign that it
rests on a handful of supernodes. The next section finds them.

Now the control: drop the feature-to-feature edges and predict from direct edges alone. With attention frozen, that does
*better* on both prompts (0.34 against −0.04, and 0.84 against 0.75). The edges between features are the reason to draw a
graph at all, and over all the supernodes they make its predictions worse. Check whether that survives the next section.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which supernodes decide?

One correlation over 83 supernodes sounds like a verdict on the whole graph. Is it? The quickest way to find out is to
leave part of the graph out and compute it again.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `leave_one_layer_out`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

For each layer that has supernodes, drop that layer's supernodes and correlate prediction and measurement over the rest.
Return a dict from the layer you left out to the correlation, sorted by layer. `keys[i]` is supernode `i`'s
`(layer, position)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def leave_one_layer_out(keys: list[tuple[int, int]], predicted: t.Tensor, measured: t.Tensor) -> dict[int, float]:
    """r(predicted, measured) without one layer's supernodes, for every layer that has any."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    layers = t.tensor([layer for layer, _ in keys])
    return {
        layer: float(pearson(predicted[layers != layer], measured[layers != layer])) for layer in layers.unique().tolist()
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_leave_one_layer_out(leave_one_layer_out)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** 12 of the 83 greater-than supernodes and 14 of the 108 Tokyo ones are at layer 0. Leave them
out, and change nothing else. Does freezing attention still make the agreement worse on greater-than? Does it still make
it better on Tokyo?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        left_out = {}
        for name, res in results.items():
            pred, free, frozen = res["predicted"], res["free"], res["frozen"]
            left_out[name] = {kind: leave_one_layer_out(res["keys"], pred, res[kind]) for kind in ["free", "frozen"]}
            above_0 = t.tensor([layer > 0 for layer, _ in res["keys"]])
            two_largest = pred.abs().topk(2).indices
            not_those_two = t.ones_like(above_0).index_fill(0, two_largest, False)
            print(f"\n{name:<43}{'free':>6}{'frozen':>8}   shift")
            for label, chosen in [("all", above_0 | True), ("without layer 0", above_0), ("without the two largest predictions", not_those_two)]:
                r_free, r_frozen, (lo, hi) = agreement_shift(pred[chosen], free[chosen], frozen[chosen])
                print(f"  {f'{label} ({int(chosen.sum())})':<42}{r_free:+.2f}   {r_frozen:+.2f}   {r_frozen - r_free:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            rank = lambda x: x.argsort().argsort().float()
            print(f"  {'rank correlation, all':<42}{pearson(rank(pred), rank(free)):+.2f}   {pearson(rank(pred), rank(frozen)):+.2f}")
            print(f"  {'direct edges only, without layer 0':<42}{pearson(res['direct'][above_0], free[above_0]):+.2f}   "
                  f"{pearson(res['direct'][above_0], frozen[above_0]):+.2f}")
            spread = (pred - pred.mean()) ** 2
            print(f"  layer 0 has {(~above_0).sum()} supernodes and {spread[~above_0].sum() / spread.sum():.0%} of the predictions' variance")
            for i in two_largest.tolist():
                layer, pos = res["keys"][i]
                print(f"  layer {layer}, {res['token_strs'][pos]!r} (pos {pos}): predicted {pred[i]:+.2f}, direct edges alone {res['direct'][i]:+.2f}")
        fig = utils.plot_leave_one_layer_out(results, left_out)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_leave_one_out.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

FILL_LEAVE_ONE_OUT

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** In the top row, find the layer that changes the answer. Then use the bottom row to explain how so
few points could do that, and say what you'd now tell someone who had only seen the signature figure.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**On greater-than, the reversal is gone.** Without layer 0, the correlation is 0.77 with attention free and 0.78 with it
frozen. Leave out any other layer and you still see the reversal. It doesn't even take all of layer 0: drop only `32`
and the last ` 17`, and you get 0.75 and 0.67. Two supernodes out of 83 turned "about right" into "no agreement at all".
**On Tokyo, a smaller rise is left**, from 0.70 to 0.85.

The bottom row shows how. A point's pull on Pearson's r grows with its distance from the mean, and layer 0 has 76% of the
variance of the greater-than predictions and 90% on Tokyo. The two labelled orange points are so far out that they tilt the
whole line. Rank correlation gives every supernode the same weight, and on greater-than it falls much less, from 0.25 to
0.10. (It's also a warning about the 0.77: most supernodes do very little, and the graph barely gets *their* order right.)

So the signature figure was true, but it isn't a verdict on the graph. It says that a few layer-0 predictions are badly
wrong, and that on greater-than, freezing attention makes those worse. From layer 1 up, freezing attention doesn't matter
on greater-than and helps a little on Tokyo. The verdict on the edges changes too: without layer 0, the full graph beats
direct edges alone on greater-than (0.78 against 0.49 with attention frozen), and they're about level on Tokyo.

Why layer 0? Look at the last lines of the output. Of the −4.64 predicted for `32`, the direct edges to the metric account
for −0.17. The rest runs through later features, and a layer-0 path can cross eleven more transcoders, each with its own
errors. That fits, but nothing here tests it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two prompts, or two tasks?

Two prompts can always disagree by accident, and one interval above only just reaches 0. The fix is more prompts, not
more decimals. Here are five greater-than prompts and six currency prompts, each with its own graph.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        prompts = {}
        for noun, century, year in [("war", 17, 32), ("plan", 16, 45), ("siege", 18, 56), ("conflict", 17, 62), ("trip", 18, 34)]:
            text = f"The {noun} lasted from the year {century}{year} to the year {century}"
            prompts[f"{noun} {century}{year}"] = ("greater-than", text, lambda logits, yy=year: greater_than_metric(logits, yy))
        for city, coin in [("Tokyo", " yen"), ("London", " pound"), ("Moscow", " rub"), ("Beijing", " yuan"), ("Berlin", " euro"), ("Paris", " euro")]:
            text = f"Fact: the currency used in the country whose capital is {city} is the"
            prompts[city] = ("currency", text, logit_diff_metric(coin, " dollar"))
        shifts = {"greater-than": {}, "currency": {}}
        print(f"{'r(predicted, measured)':<27}{'all supernodes':>18}{'without layer 0':>18}")
        print(f"{'':<27}{'free':>10}{'frozen':>8}{'free':>10}{'frozen':>8}")
        for name, (task, text, metric) in prompts.items():
            graph = build_replacement_graph(gpt2, transcoders, gpt2.to_tokens(text), metric)
            res = run_graph_test(gpt2, transcoders, graph, prune_graph(graph, 0.8), metric)
            above_0 = t.tensor([layer > 0 for layer, _ in res["keys"]])
            shifts[task][name] = {
                label: [float(pearson(res["predicted"][chosen], res[kind][chosen])) for kind in ["free", "frozen"]]
                for label, chosen in [("all supernodes", above_0 | True), ("without layer 0", above_0)]
            }
            print(f"{task:<13}{name:<14}" + "".join(f"{free:>+10.2f}{frozen:>+8.2f}" for free, frozen in shifts[task][name].values()))
        fig = utils.plot_prompt_shifts(shifts)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_more_prompts.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than war 1732       r free +0.54   frozen -0.04
greater-than plan 1645      r free +0.39   frozen -0.01
greater-than siege 1856     r free +0.35   frozen +0.26
greater-than conflict 1762  r free +0.40   frozen -0.00
greater-than trip 1834      r free +0.21   frozen +0.13
currency     Tokyo          r free +0.29   frozen +0.75
currency     London         r free +0.05   frozen +0.67
currency     Moscow         r free +0.43   frozen +0.91
currency     Beijing        r free +0.42   frozen +0.87
currency     Berlin         r free +0.79   frozen +0.59
currency     Paris          r free +0.74   frozen +0.71</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

All five greater-than prompts fall, on average from 0.38 to 0.07. Four of the six currency prompts rise, by 0.45 to 0.62,
so 1732 and Tokyo weren't flukes. With attention frozen, every currency prompt sits above every greater-than prompt.

But look at Berlin and Paris, the two prompts whose answer is ` euro`. They start high, at 0.79 and 0.74, and freezing
attention doesn't help them: Berlin falls to 0.59 and Paris hardly moves. We don't know why. That's what the extra prompts
are for: from Tokyo alone you'd have written "freezing attention always helps on this task".
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four worlds

Take one of the two supernodes that decided the greater-than result: the layer-0 features on the last ` 17`. The graph
says removing them costs the metric 2.73. In GPT-2 it costs 0.72 with attention free, and with attention frozen the
metric *gains* 2.19. We gave GPT-2 one of the graph's assumptions, and this effect moved further from the graph's number.

Maybe one assumption isn't enough. The graph holds one more thing still that we haven't touched: the LayerNorm scales.
Attention and LayerNorm can each be free or frozen, which makes four worlds.

**Make a prediction first:** with attention *and* LayerNorm frozen, GPT-2 meets both of the graph's assumptions. Will the
effect of those features then be near the graph's number?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

WORLDS = {
    "both free": (),
    "attention frozen": (ATTENTION,),
    "LayerNorm frozen": (LAYERNORM,),
    "both frozen": (ATTENTION, LAYERNORM),
}

if MAIN:
    if RUN_GPT2:
        example = results["greater-than (1732 -> 17__)"]["keys"].index((0, last_pos))
        one = {}  # the example supernode's effect in each world
        print(f"{'r(predicted, measured)':<24}{'greater-than':^20}{'Tokyo':^20}  layer 0 on")
        print(f"{'':<24}" + f"{'all':>8}{'no layer 0':>12}" * 2 + "  the last ' 17'")
        print(f"{'graph':<64}  {results['greater-than (1732 -> 17__)']['predicted'][example]:+.2f}")
        for world, freeze in WORLDS.items():
            rs = []
            for name, (graph, keep, metric) in tasks.items():
                groups, predicted = group_supernodes(graph, keep), results[name]["predicted"]
                measured = real_effect(gpt2, transcoders, graph, list(groups.values()), metric, freeze=freeze).cpu()
                above_0 = t.tensor([layer > 0 for layer, _ in groups])
                rs += [float(pearson(predicted, measured)), float(pearson(predicted[above_0], measured[above_0]))]
                if graph is gt_graph:
                    one[world] = float(measured[example])
            print(f"{world:<24}{rs[0]:>+8.2f}{rs[1]:>+12.2f}{rs[2]:>+8.2f}{rs[3]:>+12.2f}  {one[world]:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                    r, greater-than  r, Tokyo   layer 0 on the last ' 17'
graph                                           -2.73
both free                     +0.54     +0.29   -0.72
attention frozen              -0.04     +0.75   +2.19
LayerNorm frozen              +0.81     +0.42   -4.05
both frozen                   +0.49     +0.90   +0.03</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice in the last column?** It's a small factorial experiment. Suppose attention and LayerNorm react
independently, so that their contributions add up. Work out by hand what the "both free" row would then be, using only
the other three rows. Then run the cell below.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        added_up = one["attention frozen"] + one["LayerNorm frozen"] - one["both frozen"]
        print(f"if the two reactions added up, 'both free' would be {added_up:+.2f}")
        print(f"it is {one['both free']:+.2f}, so the interaction is {one['both free'] - added_up:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

FILL_INTERACTION

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

No: with both frozen, the effect is +0.03, not −2.73. GPT-2 now meets both of the graph's assumptions about attention and
LayerNorm, and the graph is still wrong about these features.

The other three rows are a small factorial experiment, so read them as one. Start from +0.03. Let only attention react,
and the effect becomes −4.05. Let only LayerNorm react, and it becomes +2.19. If the two reactions simply added up,
letting both react would give −1.89. It gives −0.72. The missing **+1.17** is an *interaction*: LayerNorm's reaction
depends on what attention did. It's larger than the −0.72 we set out to explain.

That limits what you can say:

- **You can't split −0.72 into "attention's part" and "LayerNorm's part".** What each one adds depends on whether the
  other is free. Freezing one thing at a time, as we did in the signature figure, gives you one of several answers.
- **+0.03 doesn't mean the features do nothing.** Their effect on the metric is a sum over many routes, and large pushes
  in opposite directions can cancel. To tell "no effect" from "cancelled", you'd have to block routes one by one.

What you can say is that −0.72 had the graph's sign without confirming the graph's route.

Now the correlations. Over all the supernodes, layer 0 blurs the picture again. Without it, each prompt has one
assumption that matters. On greater-than it's LayerNorm: freezing it takes the correlation from 0.77 to 0.90, and
freezing attention does nothing. On Tokyo it's attention: 0.70 to 0.85, and LayerNorm does nothing. With both frozen, the
graph gets 0.89 and 0.90.

But with layer 0 in, greater-than reaches only 0.49, even though we hold still everything the graph held still. Something
is left.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The graph's own world

With attention and LayerNorm frozen, only one difference is left between GPT-2 and the replacement model: the MLPs. One
has GPT-2's, the other has transcoders plus fixed errors. On the untouched prompt the two give the same output.

So run the *same* intervention, your `real_effect`, in both. `replacement_hooks` swaps the MLPs in, and `model.hooks`
keeps them swapped while your function runs. The graph is a linear approximation, so take small steps: a dose of 2%, and
one of 0.2%. Divide each effect by its dose to compare it with full removal. Use the unpruned graph, so that pruning can't
be to blame.

**Make a prediction first:** in the replacement model, how close will the graph's predictions be? And in GPT-2?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def replacement_hooks(model, transcoders: list[Transcoder], graph: Graph) -> list[tuple[str, Callable]]:
    """Hooks that turn GPT-2 into the replacement model: each MLP becomes its transcoder plus this prompt's fixed error."""
    _, _, errors = run_transcoders(model, transcoders, graph.tokens)
    mlp_input = {}

    def read_input(act, hook):
        mlp_input[hook.layer()] = act
        return act

    def swap_mlp(act, hook):
        layer, tc = hook.layer(), transcoders[hook.layer()]
        out = F.relu(mlp_input[layer] @ tc.W_enc + tc.b_enc) @ tc.W_dec + tc.b_dec + errors[layer]
        out[:, 0] = act[:, 0]  # BOS keeps its real MLP output, as in the graph
        return out

    layers = range(graph.n_layers)
    return [(f"blocks.{layer}.ln2.hook_normalized", read_input) for layer in layers] + [
        (f"blocks.{layer}.hook_mlp_out", swap_mlp) for layer in layers
    ]


if MAIN:
    if RUN_GPT2:
        own_world = {}
        print(f"{'everything frozen, effect / dose':<34}{'all supernodes':^30}{'without layer 0':^16}")
        print(f"{'':<34}{'r':>6}{'slope':>8}{'largest miss':>14}{'r':>10}{'slope':>8}")
        for name, (graph, keep, metric) in tasks.items():
            groups = group_supernodes(graph, keep)
            sets, above_0 = list(groups.values()), t.tensor([layer > 0 for layer, _ in groups])
            everything = t.arange(graph.n_feat, device=device)
            predicted = t.tensor([predicted_effect(graph, everything, s) for s in sets])
            per_unit = lambda dose: real_effect(gpt2, transcoders, graph, sets, metric, (ATTENTION, LAYERNORM), dose).cpu() / dose
            with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, graph)):
                runs = {"replacement model, dose 2%": per_unit(0.02), "replacement model, dose 0.2%": per_unit(0.002)}
            runs |= {"GPT-2, dose 2%": per_unit(0.02), "GPT-2, dose 0.2%": per_unit(0.002)}
            own_world[name] = {"predicted": predicted} | runs
            print(name)
            for label, measured in runs.items():
                miss = float((measured - predicted).abs().max())
                print(f"  {label:<32}{pearson(predicted, measured):6.2f}{slope(predicted, measured):8.2f}{miss:14.2f}"
                      f"{pearson(predicted[above_0], measured[above_0]):10.2f}{slope(predicted[above_0], measured[above_0]):8.2f}")
        fig = utils.plot_own_world(own_world)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_own_world.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">2% of every supernode, everything frozen               r   slope
  greater-than (1732 -&gt; 17__) replacement model     1.00    1.00
  greater-than (1732 -&gt; 17__) GPT-2                 0.40    0.21
  currency (Tokyo -&gt; yen)     replacement model     1.00    0.97
  currency (Tokyo -&gt; yen)     GPT-2                 0.52    0.16</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**In the replacement model, the squares sit on the line, and how closely depends on the step.** On Tokyo, a 2% step gives
a slope of 0.97, and one effect comes out 0.27 away from its prediction. Take a step ten times smaller, and the slope is
1.00 and the largest miss 0.11. With attention and LayerNorm frozen and the errors fixed, the ReLUs are the only nonlinear
part left. The graph treats each one as switched on or off for good, so every ReLU that switches during the step adds an
error, and a smaller step switches fewer. `predicted_effect` is right about small steps in this world. It promises nothing
about removing a whole supernode, even here.

**In GPT-2, smaller steps don't help.** The same intervention with the same things frozen gives 0.40 on greater-than and
0.52 on Tokyo at both doses, with slopes around 0.2. So this gap isn't about the size of the step. Only the MLPs differ
between the two models, so it's theirs. A transcoder is trained to match what an MLP *outputs*. Nothing trains it to match
how that output *changes* when the input moves, and the error node can't help: it is a constant, so it is right on this
prompt and silent about any other. Two functions can meet at a point and have different slopes there, and a graph is made
of slopes.

Layer 0 is hit hardest again. Without it, GPT-2 follows the graph much better: FILL_GT_NO0 on greater-than, and 0.83 with a
slope of 0.63 on Tokyo.

This is also why you wrote `real_effect` on GPT-2. Validate the graph in the replacement model with everything frozen, and
you'd report a perfect score.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Type a prompt and a metric, build its graph, and test every supernode in GPT-2. Prompts that GPT-2 gets right with a
clear foil work best. Keep them short: the graph's size grows with the number of tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        prompt, answer, foil = "When Mary and John went to the store, John gave a drink to", " Mary", " John"  # change me
        try_metric = logit_diff_metric(answer, foil)
        try_graph = build_replacement_graph(gpt2, transcoders, gpt2.to_tokens(prompt), try_metric)
        try_keep = prune_graph(try_graph, 0.8)
        res = run_graph_test(gpt2, transcoders, try_graph, try_keep, try_metric)
        r_free, r_frozen, (lo, hi) = agreement_shift(res["predicted"], res["free"], res["frozen"])
        print(f"metric {try_graph.metric_value:.2f}, {len(res['keys'])} supernodes, "
              f"error share {error_node_share(try_graph, try_keep):.2f}")
        print(f"r with attention free {r_free:+.2f}, frozen {r_frozen:+.2f}, shift {r_frozen - r_free:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        for i in res["predicted"].abs().argsort(descending=True)[:3].tolist():
            layer, pos = res["keys"][i]
            print(f"  layer {layer:>2}, {try_graph.token_strs[pos]!r:<8} predicted {res['predicted'][i]:+.2f}, "
                  f"free {res['free'][i]:+.2f}, frozen {res['frozen'][i]:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">metric 3.36, 121 supernodes, error share 0.17
r with attention free -0.04, frozen +0.74, shift +0.78 [+0.31, +1.12]
  layer  0, ' Mary'  predicted -5.63, free -0.13, frozen -0.86
  layer  0, ' John'  predicted +3.20, free -0.29, frozen +1.23
  layer  1, ' Mary'  predicted -0.72, free +0.27, frozen +0.08</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - what should I look for?</summary>

On this prompt, the indirect object identification (IOI) task from [1.4.1], freezing attention makes an even bigger
difference than on Tokyo: from −0.04 to 0.74, with an interval of +0.31 to +1.12. Layer 0 on ` John` even changes sides:
the graph predicted +3.20, GPT-2 gave −0.29, and with attention frozen it gives +1.23. That fits what you know about IOI.
Its heads decide *which* name to copy by where they look, so removing a name's features disturbs the looking first. The
sizes are still off: ` Mary` at layer 0 was predicted at −5.63 and reaches only −0.86.

Try a prompt whose answer depends less on where attention looks, such as a word completion (`" The Eiffel Tow"` with
`"er"` against `"n"`), and guess first which way the shift will go.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A graph makes numerical predictions. Test them on the model it claims to describe: in its own replacement model, small
  steps come out right by construction.
- "30 times more than random" shrank to 1.5 to 2 times once the control sat at the same site and pushed equally hard.
- Freezing attention brought GPT-2 closer to the graph on four of six currency prompts, and further from it on all five
  greater-than prompts. A good match with attention free is evidence that a graph predicts, not that its mechanism is the model's.
- A graph can be wrong in each place where it holds the model still: where attention looks, how LayerNorm rescales, and
  how the MLPs respond. You can test all three by holding the model still in the same place.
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
You've scored a planted graph's edges two ways, built and pruned real attribution graphs, and tested every supernode's
prediction in GPT-2 with attention and LayerNorm free and frozen. We ran six more experiments, each changing one thing,
and we haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental
   model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking
gives a point for every pair of runs you put in the right order. The score is for you: it isn't saved or sent anywhere.
Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

Questions 3 to 6 use GPT-2, so they need the GPU run; on a CPU, answer them anyway and skip their reveals.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. One integration step &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** With 16 steps, the largest IG score on the planted graph was 0.515, on `France -> subject-router`.

**This question changes.** You use a single integration step, which evaluates the gradient once, with every gate at 0.5.

```diff
- integrated_edge_attribution_scores(circuit, ig_steps=16)
+ integrated_edge_attribution_scores(circuit, ig_steps=1)
```

The largest IG score is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.35 | 0.35 to 0.5 | 0.5 to 0.7 | 0.7 or more |

## Q2. A parallel path &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The top path's faithfulness was 0.861: keeping its four edges keeps 1.716 of the 1.993 gap.

**This question changes.** You add a second route from `France` straight into `relation-lookup`, with weight 1.0, and
measure the same four-edge path.

```diff
- circuit = make_planted_circuit()
+ circuit = make_planted_circuit(extra_edges={(0, 2): 1.0})
```

The four-edge path's faithfulness is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.3 | 0.3 to 0.42 | 0.42 to 0.54 | 0.54 or more |

## Q3. The last layer &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** On greater-than, the graph predicts that removing the 28 layer-11 features on the last ` 17` lowers
the metric by 0.28. In GPT-2, with nothing frozen, it *raises* it by 0.97.

**This question changes.** You hold the LayerNorm scales at their clean values. Attention stays free.

```diff
- real_effect(gpt2, transcoders, gt_graph, [gt_groups[(11, last_pos)]], greater_than_metric)
+ real_effect(gpt2, transcoders, gt_graph, [gt_groups[(11, last_pos)]], greater_than_metric, freeze=("hook_scale",))
```

The metric changes by:

| a | b | c | d | e |
|---|---|---|---|---|
| below −1.0 | −1.0 to −0.5 | −0.5 to −0.1 | −0.1 to 0.5 | 0.5 or more |

## Q4. Remove only a little &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** On greater-than with nothing frozen, the graph's predictions correlated at 0.54 with GPT-2's
response to removing each supernode completely.

**This question changes.** You remove 2% of each supernode instead. Nothing is frozen, and the supernodes and the
predictions are the same.

```diff
- real_effect(gpt2, transcoders, gt_graph, sets, greater_than_metric)
+ real_effect(gpt2, transcoders, gt_graph, sets, greater_than_metric, dose=0.02)
```

The correlation is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.45 | 0.45 to 0.65 | 0.65 to 0.85 | 0.85 or more |

## Q5. The pruned graph &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In the replacement model, with attention and LayerNorm frozen and a 2% dose, the predictions of the
*full* greater-than graph correlated at 1.00 with the measured effects.

**This question changes.** You predict with the pruned graph instead: 539 of the 7104 features, enough to cover 80% of
the features' influence. The measurements stay the same.

```diff
- predicted_effect(gt_graph, t.arange(gt_graph.n_feat), supernode)
+ predicted_effect(gt_graph, gt_keep, supernode)
```

The correlation is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.7 | 0.7 to 0.8 | 0.8 to 0.9 | 0.9 or more |

## Q6. Four worlds, a new prompt &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 6 points

**From the lesson.** You measured the 1732 prompt in four worlds, with attention and LayerNorm each free or frozen.

**This question changes.** You build a graph for a new greater-than prompt, and correlate its predictions with GPT-2's
responses in the same four worlds: **A** both free, **B** attention frozen, **C** LayerNorm frozen, **D** both frozen.

```diff
- "The war lasted from the year 1732 to the year 17"
+ "The strike lasted from the year 1538 to the year 15"
```

Order A, B, C and D by correlation, lowest first, with `=` for two within 0.05 of each other. Write it like
`A < B < C = D`.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
    "Q6": "",  # e.g. "A < B < C = D": lowest correlation first, = for a tie within 0.05
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
    "Q6": "",
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("b", points=2),
        "Q2": Interval("d", points=3),
        "Q3": Interval("c", points=3),
        "Q4": Interval("a", points=3),
        "Q5": Interval("e", points=3),
        "Q6": Ranking("B < A < D < C"),
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: one integration step</summary>

**Answer: b (0.280).** With every gate at 0.5, the planted path's gradient with respect to one of its four gates is
1.716 × 0.5³ = 0.215, and `France -> subject-router` also carries a share of the shortcut and a distractor. The gradient
grows like $\alpha^3$ along the path, so its value in the middle is far below its average. Sixteen steps get within 0.002
of the exact integral (0.516); one step gets just over half of it. If you chose d, you assumed the path's effect was linear
in the gates.
</details>

<details>
<summary>Reveal - Q2: a parallel path</summary>

**Answer: d (0.474).** The new route adds 1.0 × 1.10 × 1.30 = 1.43 through `capital=Paris`, plus 0.20 through the
shortcut, so the clean metric becomes 3.62. The four-edge path still carries only its own 1.716, a smaller share of a
bigger gap. Faithfulness measures a circuit against *everything* that carries the behaviour, so a parallel route you
didn't include lowers it even though your path is still exactly right. If you chose e, you treated faithfulness as a
property of the path alone.
</details>

<details>
<summary>Reveal - Q3: the last layer</summary>

**Answer: c (−0.28), the graph's own number.** After layer 11's MLP there is nothing left but the final LayerNorm and the
unembedding. No attention, no later MLP. So the only thing the graph can get wrong about these features is the final
LayerNorm's scale: freeze it and the graph is exact. Removing 28 features at once shrinks the residual stream, the free
LayerNorm scales everything back up, and that flips the sign. Freezing *attention* would have changed nothing here. If you
chose e, you may have blamed attention, which has already happened by then.
</details>

<details>
<summary>Reveal - Q4: remove only a little</summary>

**Answer: a (0.21).** The graph is a linear approximation, so a smaller step sounds like it should help, and in the
replacement model it does. In GPT-2 it doesn't. You saw why with everything frozen: GPT-2 got 0.40 at a 2% dose and no
better at 0.2%, because its own MLPs have other slopes than the transcoders. Here attention and LayerNorm react as well. If
you chose c, you assumed that GPT-2 responds in proportion to the dose, so that 0.54 carries over. If you chose d or e,
you put the graph's errors down to the size of the step.
</details>

<details>
<summary>Reveal - Q5: the pruned graph</summary>

**Answer: e (0.98).** Dropping 6565 of the 7104 features hardly changes the predictions, and on Tokyo the same comparison
gives 0.90. The features that were pruned are many, but each has little influence, so few of the paths out of a kept
supernode needed them. That also tells you what *isn't* wrong with this graph. In GPT-2 the pruned and the full graph both
do much worse than this, so pruning isn't the main reason why the predictions fail there. If you chose c or d, you may
have read "80% of the influence" as "80% of the accuracy". If you chose a or b, you expected the dropped features to
matter together even though none of them matters alone. That can happen, and it's why you'd run this check.
</details>

<details>
<summary>Reveal - Q6: four worlds, a new prompt</summary>

**Answer: B < A < D < C** (−0.04, 0.46, 0.64 and 0.75). B came last and C first on the 1732 prompt too. A and D were almost
level there (0.54 and 0.49), so that pair was the hard one. These are correlations over *all* supernodes, so a few layer-0
predictions decide them here as well: without layer 0 the four worlds lie between FILL_STRIKE. If you put D first, you
assumed that the world closest to the graph's assumptions must give the best score. If you put B above A, you carried the
Tokyo result over to greater-than.
</details>

## What this quiz tested

- **Q1** checks that you know what the IG integral averages over, and why one step isn't enough for a deep path.
- **Q2** separates "is this path right?" from "is this path everything?".
- **Q3** asks which of the graph's assumptions can matter at a given place in the model.
- **Q4** asks whether the graph's errors come from big steps or from wrong slopes.
- **Q5** asks whether pruning is one of the reasons the predictions fail.
- **Q6** asks whether you can carry the four-worlds result to a new prompt.

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It builds one
new graph (Q6), so it takes well under a minute on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


QUIZ_EDGES = {
    "Q1": [0.2, 0.35, 0.5, 0.7],
    "Q2": [0.15, 0.3, 0.42, 0.54],
    "Q3": [-1.0, -0.5, -0.1, 0.5],
    "Q4": [0.3, 0.45, 0.65, 0.85],
    "Q5": [0.5, 0.7, 0.8, 0.9],
}

if MAIN:
    runs = {
        "Q1": float(integrated_edge_attribution_scores(make_planted_circuit(), ig_steps=1).max()),
        "Q2": faithfulness(make_planted_circuit(extra_edges={(0, 2): 1.0}), path_edges),
    }
    if RUN_GPT2:
        gt = results["greater-than (1732 -> 17__)"]
        sets = list(gt_groups.values())
        last_layer = gt_groups[(11, last_pos)]
        ln_frozen = real_effect(gpt2, transcoders, gt_graph, [last_layer], greater_than_metric, freeze=(LAYERNORM,))
        runs["Q3"] = ln_frozen.item()
        little = real_effect(gpt2, transcoders, gt_graph, sets, greater_than_metric, dose=0.02).cpu()
        runs["Q4"] = float(pearson(gt["predicted"], little))
        in_own_world = {name: own_world[name]["replacement model, dose 2%"] for name in tasks}
        runs["Q5"] = float(pearson(gt["predicted"], in_own_world["greater-than (1732 -> 17__)"]))
        yen = "currency (Tokyo -> yen)"
        print(f"Q5 on Tokyo: {pearson(results[yen]['predicted'], in_own_world[yen]):.2f}")
        strike_metric = lambda logits: greater_than_metric(logits, 38)
        strike_tokens = gpt2.to_tokens("The strike lasted from the year 1538 to the year 15")
        strike_graph = build_replacement_graph(gpt2, transcoders, strike_tokens, strike_metric)
        strike_keep = prune_graph(strike_graph, 0.8)
        strike_sets = list(group_supernodes(strike_graph, strike_keep).values())
        strike_predicted = t.tensor([predicted_effect(strike_graph, strike_keep, s) for s in strike_sets])
        q6 = {}
        for run_name, freeze in zip("ABCD", WORLDS.values()):
            measured = real_effect(gpt2, transcoders, strike_graph, strike_sets, strike_metric, freeze=freeze).cpu()
            q6[run_name] = float(pearson(strike_predicted, measured))
        q6_ranking = Ranking.from_values(q6, eps=0.05)
        print("Q6:", {k: round(v, 3) for k, v in q6.items()}, "->", q6_ranking.key_text)
        assert q6_ranking.key_text == quiz.questions["Q6"].key_text, "Q6 key has drifted"
    for question, value in runs.items():
        print(f"{question}: {value:+.3g} -> {letter(value, QUIZ_EDGES[question])}")
        assert letter(value, QUIZ_EDGES[question]) == quiz.questions[question].key, f"{question} key has drifted"
    print("The written key matches these runs.")
    if RUN_GPT2:
        fig = utils.plot_quiz_runs(runs, gt, little, in_own_world["greater-than (1732 -> 17__)"], q6, dict(zip("ABCD", WORLDS)))
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

From left to right: the planted graph's two answers (Q1 and Q2). The layer-11 supernode's effect with everything free,
with LayerNorm frozen, and in the graph (Q3): the last two are the same bar. Predicted against measured effects on
greater-than for a 2% removal in GPT-2 (Q4), with the layer-0 supernodes in orange, far from the line. The pruned graph's
predictions against the replacement model (Q5). The four worlds on the 1538 prompt (Q6).
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

The graph is a linear approximation, and you saw what a 2% step does to it. Take bigger ones: in the replacement model
with everything frozen, measure every greater-than supernode at doses of 10%, 30% and 100%. Guess first how the median
effect and the largest effect change. One of the two may surprise you.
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
## An interactive graph viewer

A pruned graph has hundreds of features. The viewer below draws one marker per supernode at (token, layer), sized by the
number of features in it and coloured by its effect in GPT-2, with the strongest edges between supernodes. Hover over a
marker to see its predicted and measured effect side by side.

Extend it: add each supernode's top output tokens to the hover text (the decoder rows times `gpt2.W_U`, as in [6.4]),
or a dropdown that switches between the two prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        res = results["greater-than (1732 -> 17__)"]
        effects = {k: (float(p), float(m)) for k, p, m in zip(res["keys"], res["predicted"], res["free"])}
        viewer = utils.graph_viewer(gt_graph, gt_groups, effects)
        viewer.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The large-model version

[1.4.2] Part 4 builds the Dallas-to-Austin graph on Gemma 3 1B IT with the `circuit-tracer` library, groups its
features into hand-named supernodes, and steers them. Everything there is what you did here, with cross-layer
transcoders and a model large enough to do two-hop reasoning reliably. Take one of its supernodes and run this lesson's
test on it: predicted against measured in Gemma itself, with attention free and frozen, and a control at the same site that
pushes equally hard.

## What this lesson doesn't show

- **Supernodes by position and layer are a crude grouping.** [1.4.2] and Ameisen et al. group features by what they
  mean, by hand. Our rule is reproducible, but a group can mix features that push the metric in opposite directions, and
  removing it averages them out.
- **One kind of intervention.** We only zeroed features. Ameisen et al. also steer features up, and swap them between
  prompts; a graph can predict one kind of intervention well and another badly.
- **Per-layer transcoders, not cross-layer ones.** The released GPT-2 transcoders each replace one MLP. Cross-layer
  transcoders, as in `circuit-tracer`, let one feature write to every later layer, which shrinks the graph and changes
  the error nodes.
- **Two tasks and one model.** The two tasks mostly reacted in opposite ways to frozen attention, but the two ` euro`
  prompts didn't join in. We don't know why, or which kind a third task would be. IOI in "Try it yourself"
  sides with Tokyo; run a few of your own.
- **Whether GPT-2 goes through Japan.** The Tokyo graph has features on ` Tokyo`, but we never looked for one that means
  Japan, or swapped it for another country's. Ameisen et al. run that swap on a larger model. Here a direct
  association would fit the measurements just as well.
- **How far to blame each transcoder.** The last experiment pins the gap on the MLPs as a group. Swap in one transcoder at
  a time and you'd learn which layer's slopes are worst: an open question worth an afternoon.
- **The error nodes are fixed, never removed.** Almost half of the credit that reaches the leaves ends at error nodes,
  and we never test what they do.

## Further reading

- [Circuit Tracing: Revealing Computational Graphs in Language
  Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (Ameisen et al., 2025), the local
  replacement model, error nodes, pruning and intervention checks this lesson follows.
- [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
  (Lindsey et al., 2025), the two-hop and many other graphs, with their intervention caveats.
- [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944) (Dunefsky et al., 2024), the
  released GPT-2 transcoders.
- [circuit-tracer](https://github.com/safety-research/circuit-tracer), the open library [1.4.2] uses.
'''
