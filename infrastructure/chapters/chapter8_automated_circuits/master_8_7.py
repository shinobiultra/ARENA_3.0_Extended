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

An attribution graph is a claim. Ask GPT-2 Small to finish *"The war lasted from the year 1732 to the year 17"*, and the
graph built from its transcoder features says that removing the layer-0 features on the token `17` should lower the
model's preference for years after 32 by **2.93**. Remove them in the real model, and it drops by **2.18**. Remove a
random set of the same size from the same layer, and it barely moves. At layer 11, the same graph predicts a drop of
0.29 for the features on `17`, and the real model *rises* by 1.00. We'll measure that gap for every supernode the graph
shows, on two prompts, and find the one thing the graph can't see.

**In this section you will:**

- check, on a planted graph, when attribution and exact ablation agree, and when their units differ;
- build a transcoder attribution graph for GPT-2 with error nodes;
- turn graph paths into quantitative predictions, and test them by intervening on the real model;
- compare against same-size random sets and a graph with its feature-to-feature edges removed, and find what the graph
  misses by freezing attention in the real model;
- explore your graph in an interactive viewer.

**Prerequisites:** [1.4.2] SAE Circuits (Parts 2 to 4), [6.4] Transcoders and Attribution Graphs, [8.2] Attribution
Patching and EAP.

**Setup:** Part 1 runs on a CPU in seconds. Parts 2 and 3 need a CUDA GPU with about 8 GB free, plus a one-off download
of GPT-2 Small's twelve released transcoders (about 1.8 GB). After the download, the whole notebook runs in about a
minute on a laptop GPU.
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

The graph is linear, so it predicts what happens when you remove a group of features. The real model isn't. You compute
both for every supernode, and compare them on one plot against matched controls.

> ##### Learning Objectives
>
> - Turn a pruned graph into a quantitative prediction by propagating a removal through it
> - Test the prediction with an intervention on the real model, and read where it fails

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how integration steps, a parallel path, a pruning threshold, a new prompt and frozen attention change a
>   result you measured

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
mean logit of those before it: the same metric as [8.1]'s greater-than task.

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
be active, and how long will one batched backward pass per 256 target nodes take to fill the whole matrix?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        import time

        gpt2 = utils.load_gpt2(device)
        transcoders = utils.load_transcoders(device)
        YEARS = t.tensor([gpt2.to_single_token(f"{y:02d}") for y in range(100)], device=device)

        def greater_than_metric(logits: t.Tensor, yy: int = 32) -> t.Tensor:
            year_logits = logits[:, -1, YEARS]
            return year_logits[:, yy + 1 :].mean(-1) - year_logits[:, :yy].mean(-1)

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
"credit" among its sources. Call that matrix $\hat A$. A node's **influence** on the metric is the credit that reaches
it along every path:

$$\text{influence} = \hat A_{\text{metric}} + \hat A_{\text{metric}} \hat A + \hat A_{\text{metric}} \hat A^2 + \dots$$

The graph is a DAG through 12 layers, so the series stops after at most 12 terms. Feature columns pass credit on (they
have rows); error and embedding columns don't.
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

Keep a vector `step` of length "all columns", starting at the metric row of $\hat A$. Only its first `n_feat` entries can
pass credit back, so the next step is `step[:n_feat] @ A_hat[:n_feat]`. Add every step to a running total.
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
        by_layer = t.bincount(gt_graph.feat_layer[gt_keep], minlength=12).tolist()
        print("kept features per layer:", by_layer)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - is that error share large?</summary>

It means about a fifth of the credit that reaches the leaves goes through what the transcoders get wrong. Ameisen et
al. report error nodes as a sizeable part of most graphs too, which is why every graph in this lesson keeps them: drop
them, and the graph would claim the features explain more than they do. Q3 in the quiz asks what pruning harder does to
this number.
</details>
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
## The real model's answer

`measured_effect` runs the real forward pass with every MLP replaced by its transcoder plus the fixed error, zeroes the
chosen features, and lets everything else respond: the attention patterns, the LayerNorm scales and every ReLU
downstream are recomputed. With nothing removed it reproduces the model exactly. It takes a batch of removal sets and
returns one metric change per set. Pass `freeze_attention=True` to hold the patterns at their clean values.

`path_prediction_report` puts the two together for every supernode, with two controls: a same-size random set of active
features from the same layer, and the direct-only prediction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def measured_effect(
    model,
    transcoders: list[Transcoder],
    graph: Graph,
    remove_sets: Sequence[Sequence[int]],
    metric_fn: Callable,
    freeze_attention: bool = False,
) -> t.Tensor:
    """Metric change in the real forward pass (errors fixed, all else recomputed) when each set of features is zeroed."""
    cache, _, errors = run_transcoders(model, transcoders, graph.tokens)
    B, P = len(remove_sets), graph.n_pos
    masks = [t.ones(B, P, tc.W_enc.shape[1], device=graph.tokens.device) for tc in transcoders]
    for b, features in enumerate(remove_sets):
        idx = t.as_tensor(list(features), dtype=t.long, device=graph.tokens.device)
        for layer in graph.feat_layer[idx].unique().tolist():
            sel = idx[graph.feat_layer[idx] == layer]
            masks[layer][b, graph.feat_pos[sel], graph.feat_id[sel]] = 0.0
    saved = {}

    def keep_input(act, hook):
        saved[hook.layer()] = act
        return act

    def replace_mlp(act, hook):
        tc, layer = transcoders[hook.layer()], hook.layer()
        out = (F.relu(saved[layer] @ tc.W_enc + tc.b_enc) * masks[layer]) @ tc.W_dec + tc.b_dec + errors[layer]
        out[:, 0] = act[:, 0]
        return out

    hooks = []
    for layer in range(graph.n_layers):
        hooks += [(f"blocks.{layer}.ln2.hook_normalized", keep_input), (f"blocks.{layer}.hook_mlp_out", replace_mlp)]
        if freeze_attention:
            name = f"blocks.{layer}.attn.hook_pattern"
            hooks.append((name, lambda act, hook: cache[hook.name].expand_as(act)))
    with t.no_grad():
        logits = model.run_with_hooks(graph.tokens.expand(B, -1), fwd_hooks=hooks)
    return metric_fn(logits) - graph.metric_value


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    return float(t.corrcoef(t.tensor([list(x), list(y)], dtype=t.float64))[0, 1])


def path_prediction_report(model, transcoders, graph: Graph, keep: t.Tensor, metric_fn: Callable, seed: int = 0) -> dict:
    """Predicted and measured effect of removing each supernode, with same-size random and direct-only controls."""
    groups = group_supernodes(graph, keep)
    keys, sets = list(groups), list(groups.values())
    gen = t.Generator().manual_seed(seed)
    not_kept = t.ones(graph.n_feat, dtype=t.bool)
    not_kept[keep.cpu()] = False
    random_sets = []
    for (layer, _), features in groups.items():
        pool = ((graph.feat_layer.cpu() == layer) & not_kept).nonzero().squeeze(-1)
        random_sets.append(pool[t.randperm(len(pool), generator=gen)[: len(features)]].tolist())
    rep = {
        "keys": keys,
        "layer": [k[0] for k in keys],
        "size": [len(s) for s in sets],
        "predicted": [predicted_effect(graph, keep, s) for s in sets],
        "direct_predicted": [predicted_effect(graph, keep, s, propagate=False) for s in sets],
        "measured": measured_effect(model, transcoders, graph, sets, metric_fn).tolist(),
        "random_predicted": [predicted_effect(graph, keep, s) for s in random_sets],
        "random_measured": measured_effect(model, transcoders, graph, random_sets, metric_fn).tolist(),
    }
    rep["corr"] = pearson(rep["predicted"], rep["measured"])
    rep["direct_corr"] = pearson(rep["direct_predicted"], rep["measured"])
    for name, lo, hi in [("early", 0, 6), ("late", 6, 12)]:
        sel = [i for i, layer in enumerate(rep["layer"]) if lo <= layer < hi]
        rep[f"corr_{name}"] = pearson([rep["predicted"][i] for i in sel], [rep["measured"][i] for i in sel])
    mean_abs = lambda xs: sum(abs(x) for x in xs) / len(xs)
    rep["mean_abs_measured"] = mean_abs(rep["measured"])
    rep["mean_abs_random"] = mean_abs(rep["random_measured"])
    return rep

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** will predicted and measured effects agree better for early-layer (0 to 5) or late-layer
(6 to 11) supernodes? Write down why, then run the next cell.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result

The second prompt is a two-step fact: *"Fact: the currency used in the country whose capital is Tokyo is the"*. GPT-2
Small answers ` yen` (its top token), and the metric is the logit of ` yen` minus ` dollar`. To get it right the model
has to go from Tokyo to Japan to the yen, somewhere inside.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        yen_metric = logit_diff_metric(" yen", " dollar")
        yen_tokens = gpt2.to_tokens("Fact: the currency used in the country whose capital is Tokyo is the")
        yen_graph = build_replacement_graph(gpt2, transcoders, yen_tokens, yen_metric)
        yen_keep = prune_graph(yen_graph, 0.8)
        print(f"yen: {yen_graph.n_feat} features, kept {len(yen_keep)}, error share {error_node_share(yen_graph, yen_keep):.3f}")
        reports = {
            "greater-than (1732 -> 17__)": path_prediction_report(gpt2, transcoders, gt_graph, gt_keep, greater_than_metric),
            "two-hop fact (Tokyo -> yen)": path_prediction_report(gpt2, transcoders, yen_graph, yen_keep, yen_metric),
        }
        for name, rep in reports.items():
            print(f"\n{name}: {len(rep['keys'])} supernodes")
            print(f"  r(predicted, measured) = {rep['corr']:.2f}   early layers {rep['corr_early']:.2f}   "
                  f"late layers {rep['corr_late']:.2f}   direct-only {rep['direct_corr']:.2f}")
            print(f"  mean |measured|: supernodes {rep['mean_abs_measured']:.3f}, same-size random {rep['mean_abs_random']:.3f}")
            biggest = sorted(range(len(rep["keys"])), key=lambda i: -abs(rep["measured"][i]))[:5]
            for i in biggest:
                layer, pos = rep["keys"][i]
                tok = gt_graph.token_strs[pos] if "greater" in name else yen_graph.token_strs[pos]
                print(f"  layer {layer:>2} {tok!r:>10} ({rep['size'][i]:>2} features): "
                      f"predicted {rep['predicted'][i]:+.3f}, measured {rep['measured'][i]:+.3f}")
        fig = utils.plot_prediction_report(reports)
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
<summary>Help - how should I read this figure?</summary>

Each coloured point is one supernode: its x is what the linear graph predicts removing it will do to the metric, and its
y is what the real model does. Points on the dashed line are perfect predictions. Grey points are same-size random sets
from the same layer, and they sit at the origin: on both prompts the graph's supernodes move the metric 30 to 40 times
more than random features do, so pruning has found the features that matter. Red circles are the same supernodes'
direct-only predictions.

On greater-than, the coloured points follow the line (r = 0.78), and the red circles don't (r = 0.22): most of what an
early feature does reaches the output *through* later features, and the graph's edges get that right.

On the Tokyo prompt, the correlation falls to 0.44. Look at which points are off: layer-0 supernodes on context tokens
like `Fact`, `:` and ` the`, which the graph says do almost nothing (x near 0) and which drop the metric by 2 to 4 in
the real model. The next cell finds out why.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What the graph can't see

The graph froze the attention patterns. Its edges carry everything a feature writes into the *values* that attention
moves, but nothing about where attention *looks*. If removing a feature changes the queries or keys of a later head, the
head attends somewhere else, and the graph has no edge for that.

That's testable. Measure the same supernodes again with the attention patterns frozen in the real model too, so the
only thing that changes is what the graph can describe.

**Make a prediction first:** on the Tokyo prompt, will the correlation with the graph's predictions go up or down?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        yen_report = reports["two-hop fact (Tokyo -> yen)"]
        yen_sets = list(group_supernodes(yen_graph, yen_keep).values())
        yen_frozen = measured_effect(gpt2, transcoders, yen_graph, yen_sets, yen_metric, freeze_attention=True).tolist()
        print(f"Tokyo prompt, r(predicted, measured): attention recomputed {yen_report['corr']:.2f}, "
              f"attention frozen {pearson(yen_report['predicted'], yen_frozen):.2f}")
        for i in sorted(range(len(yen_sets)), key=lambda i: -abs(yen_report["measured"][i]))[:5]:
            layer, pos = yen_report["keys"][i]
            print(f"  layer {layer:>2} {yen_graph.token_strs[pos]!r:>11}: predicted {yen_report['predicted'][i]:+.2f}, "
                  f"measured {yen_report['measured'][i]:+.2f}, measured with attention frozen {yen_frozen[i]:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this?</summary>

With attention frozen, the correlation jumps to 0.96, and the layer-0 supernodes on `Fact`, `:` and ` the` land close
to where the graph put them. Their real effect of -2 to -4 travels entirely through attention patterns: removing them
changes what later heads attend to, which changes what reaches the final token. That's the QK half of attention, and a
frozen-attention attribution graph is blind to it by construction. Ameisen et al. name this as the method's main
limitation.

So a graph can be right about every edge it draws and still miss a large effect, because the effect isn't an edge. When
you read a graph from [1.4.2] or Neuronpedia, a supernode with a small attribution isn't necessarily unimportant: ask
whether it could change where attention goes. Q5 asks what freezing attention does to the *other* prompt.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it

Type a prompt and a metric, build its graph, and test its strongest supernode. Prompts that GPT-2 gets right with a
clear foil work best. Keep them short: the graph's size grows with the number of tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        prompt, answer, foil = "When Mary and John went to the store, John gave a drink to", " Mary", " John"  # change me
        try_tokens = gpt2.to_tokens(prompt)
        try_metric = logit_diff_metric(answer, foil)
        try_graph = build_replacement_graph(gpt2, transcoders, try_tokens, try_metric)
        try_keep = prune_graph(try_graph, 0.8)
        try_report = path_prediction_report(gpt2, transcoders, try_graph, try_keep, try_metric)
        top = max(range(len(try_report["keys"])), key=lambda i: abs(try_report["predicted"][i]))
        layer, pos = try_report["keys"][top]
        print(f"metric {try_graph.metric_value:.3f}; {try_graph.n_feat} features, kept {len(try_keep)}; "
              f"error share {error_node_share(try_graph, try_keep):.3f}")
        print(f"strongest supernode: layer {layer}, token {try_graph.token_strs[pos]!r}: predicted "
              f"{try_report['predicted'][top]:+.3f}, measured {try_report['measured'][top]:+.3f}")
        print(f"r over {len(try_report['keys'])} supernodes: {try_report['corr']:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - what should I look for?</summary>

On the IOI prompt from [1.4] the correlation is low, about 0.2, and the strongest supernode, layer 0 on
` Mary`, is predicted at -5.6 and measured at -3.0. IOI is the classic attention-routing task: the name movers decide
*which* name to copy by where they attend, which is exactly what the graph can't see. Try a prompt whose answer
depends less on routing, such as a word completion (`" The Eiffel Tow"` with `"er"` against `"n"`), and compare.
</details>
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
prediction against the real model. We ran five more experiments, each changing one thing, and we haven't shown you any
of them. Before you see them, predict them.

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

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one. A ranking
gives a point for every pair of runs you put in the right order. The score is for you: it isn't saved or sent anywhere.
Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

Questions 3 to 5 use GPT-2, so they need the GPU run; on a CPU, answer them anyway and skip their reveals.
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
| below 0.1 | 0.1 to 0.2 | 0.2 to 0.35 | 0.35 to 0.5 | 0.5 or more |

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
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.8 | 0.8 or more |

## Q3. Prune harder &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At `node_frac=0.8` the greater-than graph kept 540 features, with an error-node share of 0.212.

**This question changes.** You keep only the features that cover 60% of the feature influence.

```diff
- gt_keep = prune_graph(gt_graph, 0.8)
+ gt_keep = prune_graph(gt_graph, 0.6)
```

The error-node share is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.2 | 0.2 to 0.23 | 0.23 to 0.3 | 0.3 or more |

## Q4. A new two-hop prompt &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** On the Tokyo prompt, predicted and measured supernode effects correlated at 0.44, and freezing
attention showed that the misses were layer-0 features on context tokens acting through attention patterns.

**This question changes.** You build the graph for a new two-hop fact that GPT-2 also gets right.

```diff
- "Fact: the currency used in the country whose capital is Tokyo is the"   (" yen" vs " dollar")
+ "Fact: the language spoken in the country whose capital is Madrid is"    (" Spanish" vs " English")
```

The correlation between predicted and measured effects over its supernodes is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.6 | 0.6 to 0.8 | 0.8 or more |

## Q5. Freeze the attention &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** On the greater-than prompt, `measured_effect` lets attention recompute its patterns after the
features are removed.

**This question changes.** You hold every attention pattern at its clean value while measuring three supernodes on the
last token, `17`: **A** is layer 0, **B** layer 8 and **C** layer 9.

```diff
- measured_effect(gpt2, transcoders, gt_graph, sets, greater_than_metric)
+ measured_effect(gpt2, transcoders, gt_graph, sets, greater_than_metric, freeze_attention=True)
```

With attention recomputed, they measured -2.18 (A), -0.98 (B) and -1.23 (C).

Order A, B and C by measured change in the metric, from most negative to least negative, with `=` for two within 0.05
of each other. Write it like `A < B < C`.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score. For Q5, write an ordering such as `"A < B < C"`.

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
    "Q5": "",  # e.g. "A < B < C": most negative first, = for a tie within 0.05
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
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=3),
        "Q4": Interval("c", points=3),
        "Q5": Ranking("C < B < A"),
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

**Answer: c (0.280).** With every gate at 0.5, the planted path's gradient with respect to one of its four gates is
1.716 × 0.5³ = 0.215, and `France -> subject-router` also carries a share of the shortcut and a distractor. The midpoint
rule with one step evaluates the path's $\alpha^4$ curve once, in the middle, where it is far below its average slope.
Sixteen steps get within 0.002 of the exact integral (0.516); one step gets just over half of it.
</details>

<details>
<summary>Reveal - Q2: a parallel path</summary>

**Answer: c (0.474).** The new route adds 1.0 × 1.10 × 1.30 = 1.43 through `capital=Paris`, plus 0.20 through the
shortcut, so the clean metric becomes 3.62. The four-edge path still carries only its own 1.716, a smaller share of a
bigger gap. Faithfulness measures a circuit against *everything* that carries the behaviour, so a parallel route you
didn't include lowers it even though your path is still exactly right.
</details>

<details>
<summary>Reveal - Q3: prune harder</summary>

**Answer: d (0.245).** Fewer kept features means less influence in the denominator, so the error share rises, but only
a little: from 0.212 to 0.245. Most of the influence sits on a few hundred features, and the ones dropped between 80% and
60% are the long tail. The error nodes' own influence doesn't change at all, because pruning only decides which features
we look at, not what the transcoders get wrong.
</details>

<details>
<summary>Reveal - Q4: a new two-hop prompt</summary>

**Answer: c (0.49).** The Madrid prompt has the same shape as the Tokyo one, so it fails in the same way: layer-0
features on its context tokens change where later heads attend, and the graph can't see it. A good mental model said
"about the same as Tokyo", because the blind spot belongs to the method and the prompt's structure, not to the fact
being asked.
</details>

<details>
<summary>Reveal - Q5: freeze the attention</summary>

**Answer: C < B < A.** B and C barely move (-1.10 and -1.26): late features on the last token act through the few layers
above them, and there is little attention left to re-route. A flips sign, from -2.18 to **+1.11**. With attention
recomputed, the graph's prediction for A (-2.93) looked good; with attention frozen, which is the graph's own
assumption, the real model disagrees in sign. Over all supernodes, freezing attention *lowers* the greater-than
correlation from 0.78 to 0.17.

So on greater-than, the graph matched the real model partly by luck: the attention re-routing it can't see and the
LayerNorm and ReLU changes it ignores happen to cancel. On Tokyo, freezing attention fixed everything. A high
correlation is evidence that a graph predicts, not that its mechanism is right; that takes the frozen and unfrozen
measurements together.
</details>

## What this quiz tested

- **Q1** checks that you know what the IG integral averages over, and why one step isn't enough for a deep path.
- **Q2** separates "is this path right?" from "is this path everything?".
- **Q3** asks what an error-node share depends on, and what it doesn't.
- **Q4** asks whether the signature result is about one prompt or about where in the model a supernode sits.
- **Q5** asks whether a graph that predicts well is right for the right reason.

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It builds one
new graph (Q4), so it takes under a minute on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES_Q1 = [0.1, 0.2, 0.35, 0.5]
EDGES_Q2 = [0.2, 0.4, 0.6, 0.8]
EDGES_Q3 = [0.15, 0.2, 0.23, 0.3]
EDGES_Q4 = [0.2, 0.4, 0.6, 0.8]

if MAIN:
    q1 = float(integrated_edge_attribution_scores(make_planted_circuit(), ig_steps=1).max())
    parallel = make_planted_circuit(extra_edges={(0, 2): 1.0})
    q2 = faithfulness(parallel, path_edges)
    print(f"Q1: largest IG score with one step: {q1:.4f}")
    print(f"Q2: faithfulness of the path with a parallel route: {q2:.4f}")
    assert letter(q1, EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), constrained_layout=True)
    axes[0].bar(["Q1 IG, 1 step", "Q2 faithfulness"], [q1, q2], color="#2a6f97")
    axes[0].set(title="Planted graph", ylim=(0, 1))
    if RUN_GPT2:
        q3 = error_node_share(gt_graph, prune_graph(gt_graph, 0.6))
        print(f"Q3: error-node share at node_frac=0.6: {q3:.4f}")
        assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
        madrid_metric = logit_diff_metric(" Spanish", " English")
        madrid_tokens = gpt2.to_tokens("Fact: the language spoken in the country whose capital is Madrid is")
        madrid_graph = build_replacement_graph(gpt2, transcoders, madrid_tokens, madrid_metric)
        madrid_report = path_prediction_report(
            gpt2, transcoders, madrid_graph, prune_graph(madrid_graph, 0.8), madrid_metric
        )
        q4 = madrid_report["corr"]
        madrid_top = gpt2.tokenizer.decode(gpt2(madrid_tokens)[0, -1].argmax())
        print(f"Q4: Madrid prompt, top token {madrid_top!r}, metric {madrid_graph.metric_value:.3f}: r = {q4:.3f} over "
              f"{len(madrid_report['keys'])} supernodes")
        assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
        gt_sets = group_supernodes(gt_graph, gt_keep)
        last = gt_graph.n_pos - 1
        q5_sets = {"A": gt_sets[(0, last)], "B": gt_sets[(8, last)], "C": gt_sets[(9, last)]}
        frozen = measured_effect(gpt2, transcoders, gt_graph, list(q5_sets.values()), greater_than_metric, True)
        free = measured_effect(gpt2, transcoders, gt_graph, list(q5_sets.values()), greater_than_metric)
        q5_values = dict(zip(q5_sets, frozen.tolist()))
        q5_ranking = Ranking.from_values(q5_values, eps=0.05)
        print("Q5: frozen attention:", {k: round(v, 3) for k, v in q5_values.items()}, "->", q5_ranking.key_text)
        print("    free attention:  ", {k: round(v, 3) for k, v in zip(q5_sets, free.tolist())})
        gt_rep = reports["greater-than (1732 -> 17__)"]
        all_frozen = measured_effect(gpt2, transcoders, gt_graph, list(gt_sets.values()), greater_than_metric, True)
        print(f"    all {len(gt_sets)} supernodes: r(predicted, measured) {gt_rep['corr']:.2f} with attention recomputed, "
              f"{pearson(gt_rep['predicted'], all_frozen.tolist()):.2f} with attention frozen")
        assert q5_ranking.key_text == quiz.questions["Q5"].key_text, "Q5 key has drifted"
        axes[1].bar(["0.8", "0.6"], [error_node_share(gt_graph, gt_keep), q3], color="#c1121f")
        axes[1].set(title="Q3: error-node share by node_frac", ylim=(0, 0.5))
        axes[2].scatter(madrid_report["predicted"], madrid_report["measured"], c=madrid_report["layer"], cmap="viridis")
        axes[2].axline((0, 0), slope=1, color="black", lw=0.8, ls="--")
        axes[2].set(title=f"Q4: Madrid, r = {q4:.2f}", xlabel="predicted", ylabel="measured")
        x = t.arange(3)
        axes[3].bar(x - 0.2, free.tolist(), width=0.4, label="attention recomputed", color="#8d99ae")
        axes[3].bar(x + 0.2, frozen.tolist(), width=0.4, label="attention frozen", color="#2d6a4f")
        axes[3].set_xticks(x.tolist(), ["A layer 0", "B layer 8", "C layer 9"])
        axes[3].set(title="Q5: measured change on '17'")
        axes[3].legend(fontsize=8)
    print("The written key matches these runs.")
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
# ☆ Bonus
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An interactive graph viewer

A pruned graph has hundreds of features. The viewer below draws one marker per supernode at (token, layer), sized by the
number of features in it and coloured by its measured effect, with the strongest edges between supernodes. Hover over a
marker to see its predicted and measured effect side by side.

Extend it: add each supernode's top output tokens to the hover text (the decoder rows times `gpt2.W_U`, as in [6.4]),
or a dropdown that switches between the two prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        rep = reports["greater-than (1732 -> 17__)"]
        effects = {k: (p, m) for k, p, m in zip(rep["keys"], rep["predicted"], rep["measured"])}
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
test on it: predicted against measured, with a same-size random control.

## What this lesson doesn't show

- **Supernodes by position and layer are a crude grouping.** [1.4.2] and Ameisen et al. group features by what they
  mean, by hand. Our rule is reproducible, but a group can mix features that push the metric in opposite directions, and
  removing it averages them out.
- **One kind of intervention.** We only zeroed features. Ameisen et al. also steer features up, and swap them between
  prompts; a graph can predict one kind of intervention well and another badly.
- **Per-layer transcoders, not cross-layer ones.** The released GPT-2 transcoders each replace one MLP. Cross-layer
  transcoders, as in `circuit-tracer`, let one feature write to every later layer, which shrinks the graph and changes
  the error nodes.
- **Three prompts and one model.** The attention blind spot showed on Tokyo, Madrid and IOI, and the lucky cancellation
  on greater-than; we haven't found out *what* cancels there. That's an open question worth an afternoon: measure with
  attention frozen and the LayerNorm scales recomputed, then the reverse.
- **The error nodes are fixed, never removed.** A fifth of the graph's credit sits on error nodes, and we never test
  what they do. Zeroing them would leave the replacement model rather than test it.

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
