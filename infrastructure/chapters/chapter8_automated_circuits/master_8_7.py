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
GPT-2 Small finishes *"The war lasted from the year 1732 to the year 17"* with years after 32. An attribution graph of
that prompt, built from transcoder features, credits twelve layer-0 features on the token `32`: remove them, it says,
and the model's preference for later years should fall by **4.64**. Remove them in GPT-2, and it falls by **0.35**. For
35 layer-8 features on the last ` 17`, the graph says 1.71 and GPT-2 says **2.16**.

Same graph, same arithmetic: one prediction is thirteen times too large, and one is about right. An attribution graph
is a linear stand-in, made by holding parts of the model still. Which of its predictions can you trust? When one
fails, is the graph's arithmetic wrong, is the stand-in wrong about GPT-2, or does GPT-2 react in ways the graph left
out? You'll test each of these on GPT-2 itself.

You built your first attribution graph in [1.4.2]. This lesson doesn't build a better one. It tests the kind you have.

**In this section you will:**

- check, on a planted graph, what an edge's score means;
- build an attribution graph for GPT-2 with error nodes, prune it by influence, and read what it says;
- turn it into quantitative predictions, and write the intervention on GPT-2 that could prove them wrong;
- find out which supernodes (groups of features at one layer and one token) decide the result, on eleven prompts;
- draw which of the graph's predictions come true in GPT-2, layer by layer, and test two explanations of what you see;
- build a control at the same site that pushes equally hard, and see how much of a 30-fold advantage is left.

**Prerequisites:** [1.4.2] SAE Circuits (Parts 2 to 4), [6.4] Transcoders, [8.2] Attribution
Patching and EAP.

**Setup:** Part 1 runs on a CPU in seconds. Parts 2 and 3 need a CUDA GPU with about 7 GB free, plus a one-off download
of GPT-2 Small's twelve released transcoders (about 1.8 GB). After the download, the whole notebook runs in about
three minutes on a laptop GPU. Without a GPU, you can set `RUN_GPT2 = True` in the setup cell: the notebook then uses two
prompts instead of eleven, and each graph takes several minutes to build.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The planted graph

A warm-up on a seven-node graph we wrote by hand. You score its edges two ways, exactly and with integrated gradients,
and see how an attribution graph's edges differ from both.

> ##### Learning Objectives
>
> - Compute exact edge-ablation effects and edge-gate integrated gradients, and explain why their units differ
> - Say what an attribution graph's edge weight measures, and what it doesn't

### 2️⃣ A real graph

GPT-2 Small with released per-layer transcoders. You compute every direct edge between features, prune the graph by
influence, and group it into supernodes.

> ##### Learning Objectives
>
> - Explain what freezing attention and LayerNorm does to the model, and why error nodes are needed
> - Compute each node's total influence on the output, and prune the graph to 80% of it
> - Measure how much of the graph's influence sits on error nodes
> - Read a pruned graph as a story about the prompt, and say what evidence that story still lacks

### 3️⃣ Do paths predict interventions?

The graph is linear, so it predicts what happens when you remove a group of features. You write the experiment that
could prove it wrong: remove the same features from GPT-2 itself. Then you find out which predictions hold, and why the
others don't.

> ##### Learning Objectives
>
> - Turn a pruned graph into a quantitative prediction by propagating a removal through it
> - Implement the intervention on GPT-2 itself, with whatever the graph holds fixed held still or free
> - Check whether a result over all the supernodes rests on a few of them
> - Run one intervention in two models, and measure layer by layer which of the graph's promises GPT-2 keeps
> - Swap MLPs between the two models one at a time, and say what each layer's share of the gap can and can't tell you
> - Tell "this feature is badly modelled" from "this place in the network is badly modelled" with one experiment
> - Build a control at the same layer and position that pushes equally hard

### 🎯 Held-out Quiz

Six experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how fewer integration steps, other swapped MLPs, a frozen LayerNorm, a smaller step, half a removal and another
>   place of entry change a result you measured

### ☆ Bonus

An interactive graph viewer, a finer look at attention and LayerNorm, a second score for circuits, the large-model
version in [1.4.2], and what this lesson doesn't show.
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
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from typing import Callable, Sequence

import torch as t
import torch.nn.functional as F
from scipy.stats import wilcoxon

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
from part7_attribution_graphs.utils import (
    Graph,
    PlantedCircuit,
    Transcoder,
    build_replacement_graph,
    edge_list,
    make_planted_circuit,
    run_transcoders,
)

if MAIN:
    device = "cuda" if t.cuda.is_available() else "cpu"
    print(f"torch={t.__version__} | device={device}")
    RUN_GPT2 = device == "cuda"  # without a GPU: set this to True for the slow path, two prompts instead of eleven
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

A warm-up: before we trust a graph built from a real model, we need a case where we know the answer. Here is one with
seven nodes, in topological order. Each node's value is its input plus the weighted sum of the nodes before it, so the
graph is linear and every path's contribution is the product of its edge weights.

```
France --1.00--> subject-router --1.20--> relation-lookup --1.10--> capital=Paris --1.30--> logit
                                                  \______________0.20______________________/
plus three weak distractor routes through syntax-router and style-cleanup
```

The planted path contributes 1.00 × 1.20 × 1.10 × 1.30 = 1.716 of the logit's 1.993. The `relation-lookup -> logit`
shortcut adds 0.24 and the distractors 0.037. The corrupt input switches `France` off, so the corrupt logit is 0.

`make_planted_circuit()` returns this graph, with `weights[source, target]` and `clean_inputs` among its fields, and
`edge_list` lists its edges. Its forward pass is below.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def planted_metric(circuit: PlantedCircuit, edge_mask: t.Tensor | None = None, inputs: t.Tensor | None = None) -> t.Tensor:
    """Run the DAG with each edge's weight multiplied by `edge_mask` (default: all ones); return the target node."""
    weights = circuit.weights * (t.ones_like(circuit.weights) if edge_mask is None else edge_mask)
    values = []
    x = circuit.clean_inputs if inputs is None else inputs
    for node in range(len(circuit.node_names)):
        incoming = sum((values[s] * weights[s, node] for s in range(node)), t.tensor(0.0))
        values.append(x[node] + incoming)
    return values[circuit.node_names.index(circuit.target_node)]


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

Two ways to score an edge. You've met both in [8.2], and [8.6] compares an exact effect with a gradient on a planted
circuit too. What's new comes at the end of this part: a third score, the attribution graph's own edge weight, which is
neither of the two.

- **Exact ablation.** Set one edge's mask to 0, rerun, and record how much the metric drops. One forward pass per edge.
- **Edge-gate integrated gradients.** Scale all the edges' gates $g_e$ together from 0 to 1. An edge's score is its
  gradient averaged along that line:

$$\text{IG}_e = \int_0^1 \frac{\partial\, \text{metric}}{\partial g_e}\Big|_{g = \alpha \mathbf{1}} \, d\alpha \approx \frac{1}{n}\sum_{k=0}^{n-1} \frac{\partial\, \text{metric}}{\partial g_e}\Big|_{g = \frac{k + 1/2}{n} \mathbf{1}}.$$

Both functions return a `(nodes, nodes)` tensor that is zero wherever there is no edge.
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
four edges. That's why the IG scores add up to the metric (1.990 against 1.993 here, and exactly in the limit of many
steps). The two methods agree on the *ranking* of the edges here, but not on the units.

**An attribution graph uses a third unit.** Its edge weight is what the source adds to *one target*: the source's value
times the weight between them. `relation-lookup` has the value 1.2 and its edge to `capital=Paris` has the weight 1.10,
so that edge would be 1.32. In a linear graph this is exactly what the target loses when you remove the source. It isn't
what the *output* loses: for that, you have to follow the loss along every path that leaves the target. Part 3 does so.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Exact ablation charges every edge on a path for the whole path. Integrated gradients splits the path among its edges,
  so its scores add up to the metric. An attribution graph's edge is a third thing: what one source adds to one target.
- In a linear graph, the effect of a removal on the output is the sum over all the paths it cuts. Here the graph *was* the
  model, so nothing it said could be wrong. That's about to change.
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
al. (2025) has three steps, and each one makes one more part of the model linear.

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
mean logit of the years up to and including `32`. ([8.1] compares *probabilities* instead, so don't compare numbers
between the lessons. With the last LayerNorm frozen, a logit is linear in what each node writes, and a probability
isn't.)

You built this graph by hand in [1.4.2], so here we import `build_replacement_graph(model, transcoders, tokens,
metric_fn)`. It returns a `Graph` with `N` active features:

| field | what it holds |
|---|---|
| `feat_layer`, `feat_pos`, `feat_id`, `feat_act` | for each feature: its layer, token position, index in that layer's transcoder, and activation on this prompt |
| `adjacency` | shape `(N + 1, N + layers * positions + positions)`: row = target, column = source |
| `n_feat`, `n_err`, `n_layers`, `n_pos` | the number of features, error nodes, layers and positions |
| `tokens`, `token_strs`, `metric_value` | the prompt, and the metric GPT-2 gets on it |

The columns are the features, then the error nodes (one per layer and position), then the embeddings (one per position).
The rows are the features, then the metric.

<details>
<summary>What happens inside `build_replacement_graph`?</summary>

1. `run_transcoders` runs the prompt once and caches the attention patterns, the LayerNorm scales, every feature's
   activation and every error `mlp_out - transcoder_out`. (The transcoders weren't trained on the first position, so
   its whole MLP output counts as error.)
2. For a batch of target nodes, it copies the prompt once per target and rebuilds the MLP outputs from leaves: one
   scalar per feature, per error node and per embedding. Patterns and scales are overwritten with the cached ones.
3. One backward pass gives each copy the gradient of its own target. Gradient times value is that target's row.
</details>
'''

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
credit stops there. Credit can pass through at most one feature per layer, so with 12 layers the series ends after at
most 13 terms: $m$, plus one per layer.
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
## What does the graph say?

Time to look at it. A supernode's write is a vector in the residual stream, so we can ask which tokens it pushes up,
just as [6.2] did for single features: multiply it by the unembedding. For the late supernodes on the last ` 17` we can do
better, because the metric is about years: read off the push on each of the hundred tokens `00` to `99`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def supernode_write(transcoders: list[Transcoder], graph: Graph, features: list[int]) -> t.Tensor:
    """The vector that one site's features write into the residual stream together."""
    decoder = transcoders[int(graph.feat_layer[features[0]])].W_dec
    return graph.feat_act[features] @ decoder[graph.feat_id[features]]


if MAIN:
    if RUN_GPT2:
        W_U = gpt2.W_U - gpt2.W_U.mean(-1, keepdim=True)
        influence = node_influence(gt_graph)
        ranked = sorted(gt_groups, key=lambda key: -float(influence[gt_groups[key]].sum()))
        labels, year_push = {}, {}
        for layer, pos in ranked[:12]:
            push = supernode_write(transcoders, gt_graph, gt_groups[(layer, pos)]) @ W_U
            labels[(layer, pos)] = [gpt2.to_single_str_token(i) for i in push.topk(5).indices.tolist()]
            print(f"layer {layer:>2}, {gt_graph.token_strs[pos]!r:<10} influence {float(influence[gt_groups[(layer, pos)]].sum()):.3f}   "
                  f"pushes up {labels[(layer, pos)]}")
            if pos == gt_graph.n_pos - 1 and layer >= 8:  # the last token's four largest
                year_push[layer] = (push[YEARS] - push[YEARS].mean()).cpu()
        fig = utils.plot_supernode_graph(gt_graph, gt_groups, influence, labels, year_push, first_year=32)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_supernodes.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Read the left panel from the bottom up. Where is the year `32` read, where does its information
go, and what do the last supernodes push up? Is there anything the graph finds important that you can't make sense of?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer  9, ' 17'      influence 0.165   pushes up ['68', '69', '54', '58', '74']
layer 10, ' 17'      influence 0.156   pushes up ['49', '51', '54', '56', '53']
layer  8, ' 17'      influence 0.088   pushes up ['40', '85', '35', '30', '45']
layer 11, ' 17'      influence 0.082   pushes up ['47', '67', '78', '48', '74']
layer  0, '32'       influence 0.072   pushes up ['00', '50', '30', '80', 'mm']
layer  7, ' 17'      influence 0.035   pushes up ['actionDate', '09', '08', '07', '02']
layer  0, ' 17'      influence 0.034   pushes up ['76', 'th', 'MH', '87', '89']
layer  0, ' 17'      influence 0.032   pushes up ['th', '76', 'rd', '89', '87']
layer  6, ' 17'      influence 0.031   pushes up ['leans', 'lean', 'ptive', 'rated', 'PP']
layer  0, ' lasted'  influence 0.029   pushes up [' therap', ' lasting', ' lasted', ' Gleaming', ' longer']
layer  0, ' from'    influence 0.028   pushes up [' afar', ' whence', ' thence', ' abroad', ' inside']
layer  4, '32'       influence 0.026   pushes up [' thanks', ' Mexican', 'istas', '–', 'Footnote']</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - what does the graph say?</summary>

It tells a readable story. Layer 0 writes what each token is. Credit from `32` climbs through a column of supernodes on
that token, crosses to the last ` 17`, and ends in four large supernodes there, in layers 8 to 11. Those push up two-digit
numbers, and the right panel shows which: layers 9 and 10 push the years up to 32 down, and the years after it up. That's
the behaviour itself, written into the residual stream by 68 features.

Much of the rest is hard to read. The supernodes on `32` in layers 1 to 4 push up tokens with no clear link to years. They
may carry something that only later layers can use, or they may be mixtures of unrelated features.

A good story isn't evidence, though. The graph makes numerical claims too, such as how much the metric falls when you
remove `32` at layer 0. Part 3 checks those.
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

That's the graph's quantitative claim. Features outside the pruned graph, error nodes and embeddings stay fixed.

One thing in this rule can't be right for a big removal. An activation can't go below zero, so no feature can lose
more than all of itself, but nothing stops the rule from giving $r_d = -3$. The graph is linear, and a ReLU is only
linear until it switches off. So we'll also compute a version with a **floor**: whenever a feature's $r_d$ falls below
−1, set it to −1 before passing it on.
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
features in layer order. With `floor=True`, no feature's relative change may fall below −1. With `propagate=False`, return
the direct-only prediction instead: the removed features' own edges to the metric, with nothing passed on. That's the
control for "do the edges between features matter?".
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def predicted_effect(
    graph: Graph, keep: t.Tensor, remove: Sequence[int], propagate: bool = True, floor: bool = False
) -> float:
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
                if floor:
                    r[idx] = r[idx].clamp_min(-1.0)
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

There's a trap here. The replacement model is right there, and with the error nodes in place it gives exactly GPT-2's
output on this prompt. But every MLP in it is a transcoder plus a constant. Matching GPT-2 on one input says nothing
about matching how GPT-2 *reacts* when you change something.

So leave every weight of GPT-2 alone. A feature's whole contribution is the vector it writes into the
residual stream at its layer and position, $a_s \mathbf{d}_s$ (activation times decoder row). To remove it, let the real
MLP compute its output and subtract that vector. Everything downstream then reacts as it really does.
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

`run_transcoders(model, transcoders, tokens)` returns `(cache, acts, errors)`. Its cache already holds every pattern and
scale.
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
## What the graph held still

Now for the real test: does each supernode's prediction match what GPT-2 does? Every prediction was made with the
attention patterns frozen. The graph has edges for what a feature adds to the *values* that attention moves, and none
for where attention *looks*.

So measure every supernode twice: with **attention free**, GPT-2 as it is, and with **attention frozen**, every
pattern held at its clean value as the graph assumes. If attention's reactions are what the graph misses, freezing
them should bring GPT-2 closer to its predictions.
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
**Make a prediction first:** we'll do this on eleven prompts, five like *"The war lasted from the year 1732 to the
year 17"* and six like *"Fact: the currency used in the country whose capital is Tokyo is the"*, where the metric is
the logit of ` yen` minus ` dollar`. Will freezing attention raise the correlation between predicted and measured
effects on both tasks, on neither, or on only one of them?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MAIN_PROMPTS = {"war 1732": "greater-than (1732 -> 17__)", "Tokyo": "currency (Tokyo -> yen)"}


def run_graph_test(model, transcoders, graph: Graph, keep: t.Tensor, metric_fn: Callable) -> dict:
    """Every supernode's predicted effect, and its effect in the model with nothing, attention, or everything frozen."""
    groups = group_supernodes(graph, keep)
    sets = list(groups.values())
    predict = lambda propagate: t.tensor([predicted_effect(graph, keep, s, propagate) for s in sets])
    measure = lambda *freeze: real_effect(model, transcoders, graph, sets, metric_fn, freeze=freeze).cpu()
    return {
        "keys": list(groups),
        "token_strs": graph.token_strs,
        "above_0": t.tensor([layer > 0 for layer, _ in groups]),  # which supernodes are not at layer 0
        "predicted": predict(True),
        "direct": predict(False),
        "free": measure(),
        "frozen": measure(ATTENTION),
        "both": measure(ATTENTION, LAYERNORM),
    }


if MAIN:
    if RUN_GPT2:
        prompts = {}
        for noun, century, year in [("war", 17, 32), ("plan", 16, 45), ("siege", 18, 56), ("conflict", 17, 62), ("trip", 18, 34)]:
            text = f"The {noun} lasted from the year {century}{year} to the year {century}"
            metric = lambda logits, yy=year: greater_than_metric(logits, yy)
            prompts[f"{noun} {century}{year}"] = ("greater-than", text, str(year), metric)
        for city, coin in [("Tokyo", " yen"), ("London", " pound"), ("Moscow", " rub"), ("Beijing", " yuan"), ("Berlin", " euro"), ("Paris", " euro")]:
            text = f"Fact: the currency used in the country whose capital is {city} is the"
            prompts[city] = ("currency", text, f" {city}", logit_diff_metric(coin, " dollar"))
        tested, tasks = {}, {}
        for name, (task, text, key_token, metric) in prompts.items():
            if device == "cpu" and name not in MAIN_PROMPTS:
                continue  # a graph takes minutes on a CPU
            graph = gt_graph if name == "war 1732" else build_replacement_graph(gpt2, transcoders, gpt2.to_tokens(text), metric)
            keep = prune_graph(graph, 0.8)
            res = run_graph_test(gpt2, transcoders, graph, keep, metric)
            res["r_free"], res["r_frozen"], (lo, hi) = agreement_shift(res["predicted"], res["free"], res["frozen"])
            at_key = (graph.feat_layer == 0) & (graph.feat_pos == graph.token_strs.index(key_token))
            res["key_write"] = supernode_write(transcoders, graph, at_key.nonzero().squeeze(-1).tolist())  # for later
            tested[name] = res | {"task": task, "metric": metric, "graph": replace(graph, adjacency=None)}
            if name in MAIN_PROMPTS:
                tasks[MAIN_PROMPTS[name]] = (graph, keep, metric)
                print(f"{MAIN_PROMPTS[name]:<29} r(predicted, measured) {res['r_free']:+.2f} with attention free, "
                      f"{res['r_frozen']:+.2f} frozen: shift {res['r_frozen'] - res['r_free']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        results = {MAIN_PROMPTS[name]: tested[name] for name in MAIN_PROMPTS}
        fig = utils.plot_prompt_shifts(tested)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_more_prompts.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Write down one sentence on what freezing attention does to each task, and a guess at the reason.
You'll need it in a moment.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than (1732 -&gt; 17__)   r(predicted, measured) +0.54 with attention free, -0.04 frozen: shift -0.58 [-1.14, +0.02]
currency (Tokyo -&gt; yen)       r(predicted, measured) +0.29 with attention free, +0.75 frozen: shift +0.46 [+0.09, +0.67]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The two tasks go opposite ways. On all five greater-than prompts, GPT-2 follows the graph *less* once attention can't
react: the average correlation falls from 0.38 to 0.07. On four of the six currency prompts it follows the graph more.

It's tempting to explain this straight away: "on greater-than, the graph was right for the wrong reason". Two things
should stop you. The five greater-than prompts are one sentence with other words filled in, so that's one result and
not five. And the intervals are wide: on 1732 the shift is −0.58, somewhere between −1.14 and +0.02. With 83
supernodes, that means a few of them carry the result. Before you explain a pattern, find out which points make it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which supernodes decide?

An interval as wide as [−1.14, +0.02] says that some supernodes count for far more than others. The quickest way to
find them is to leave part of the graph out and compute the correlation again.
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
            pred, free, frozen, above_0 = (res[k] for k in ["predicted", "free", "frozen", "above_0"])
            left_out[name] = {kind: leave_one_layer_out(res["keys"], pred, res[kind]) for kind in ["free", "frozen"]}
            print(f"\n{name:<44}{'free':>5}{'frozen':>8}   shift, 95% interval")
            for label, chosen in [("all", above_0 | True), ("without layer 0", above_0)]:
                r_free, r_frozen, (lo, hi) = agreement_shift(pred[chosen], free[chosen], frozen[chosen])
                print(f"  {f'{label} ({int(chosen.sum())})':<42}{r_free:+.2f}   {r_frozen:+.2f}   {r_frozen - r_free:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            rank = lambda x: x.argsort().argsort().float()
            print(f"  {'rank correlation, all':<42}{pearson(rank(pred), rank(free)):+.2f}   {pearson(rank(pred), rank(frozen)):+.2f}")
            spread = (pred - pred.mean()) ** 2
            print(f"  layer 0 has {(~above_0).sum()} supernodes and {spread[~above_0].sum() / spread.sum():.0%} of the predictions' variance")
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
**What do you notice?** In the top row, find the layer that changes the answer. Then use the bottom row to explain how so
few points could do that. What happens to the sentence you wrote down?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than (1732 -&gt; 17__)                  free  frozen   shift, 95% interval
  all (83)                                  +0.54   -0.04   -0.58 [-1.14, +0.02]
  without layer 0 (71)                      +0.77   +0.78   +0.00 [-0.06, +0.05]
  rank correlation, all                     +0.25   +0.10
  layer 0 has 12 supernodes and 76% of the predictions' variance

currency (Tokyo -&gt; yen)                      free  frozen   shift, 95% interval
  all (108)                                 +0.29   +0.75   +0.46 [+0.09, +0.67]
  without layer 0 (94)                      +0.70   +0.85   +0.15 [+0.03, +0.40]
  rank correlation, all                     +0.45   +0.58
  layer 0 has 14 supernodes and 90% of the predictions' variance</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**On greater-than, the reversal is gone.** Without layer 0, the correlation is 0.77 with attention free and 0.78 with it
frozen. Leave out any other layer and you still see the reversal. **On Tokyo, a smaller rise is left**, from 0.70 to 0.85.

The bottom row shows how. A point's pull on Pearson's r grows with its distance from the mean, and layer 0 has 76% of
the variance of the greater-than predictions and 90% on Tokyo. The two labelled points alone tilt the whole line.
(Rank correlation gives every supernode the same weight, and on greater-than it only moves from 0.25 to 0.10.)

So the reversal said nothing about attention and greater-than as such. A few layer-0 predictions are badly wrong, and
freezing attention moves those few effects a long way.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
It would be easy to stop here and report: "layer 0 is broken, and for the rest of the graph r = 0.77". Does that
number hide something too?

**Make a prediction first:** apply your `leave_one_layer_out` to what is left, the supernodes above layer 0. Will r
stay near 0.77 whichever layer you drop? And if you drop the two layers with the largest predictions? The cell also
shows the closest GPT-2 gets to the graph's assumptions, with LayerNorm frozen as well as attention.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        kinds = {"free": "nothing frozen", "frozen": "attention frozen", "both": "both frozen"}
        for name, res in results.items():
            above_0, pred = res["above_0"], res["predicted"]
            keys = [key for key in res["keys"] if key[0] > 0]
            layers = t.tensor([layer for layer, _ in res["keys"]])
            spread = (pred - pred[above_0].mean()) ** 2 * above_0
            share = {layer: float(spread[layers == layer].sum() / spread.sum()) for layer in range(1, 12)}
            a, b = sorted(sorted(share, key=share.get)[-2:])
            print(f"\n{name}: r without layer 0, leaving out one more layer")
            print(f"  {'layer left out':<22}" + "".join(f"{layer:>6}" for layer in range(1, 12)))
            for kind, label in kinds.items():
                again = leave_one_layer_out(keys, pred[above_0], res[kind][above_0])
                print(f"  {label:<22}" + "".join(f"{again[layer]:>+6.2f}" for layer in range(1, 12)))
            print(f"  layers {a} and {b} have {share[a] + share[b]:.0%} of the variance of these predictions. Without both:")
            rest = above_0 & (layers != a) & (layers != b)
            print(f"  {int(rest.sum())} supernodes left: " + ", ".join(f"r {pearson(pred[rest], res[kind][rest]):+.2f} ({label})" for kind, label in kinds.items()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than (1732 -&gt; 17__): r without layer 0, leaving out one more layer
  layer left out             1     2     3     4     5     6     7     8     9    10    11
  nothing frozen         +0.81 +0.79 +0.78 +0.78 +0.77 +0.80 +0.78 +0.64 +0.70 +0.77 +0.84
  attention frozen       +0.81 +0.78 +0.78 +0.78 +0.77 +0.79 +0.78 +0.65 +0.70 +0.77 +0.84
  both frozen            +0.92 +0.91 +0.91 +0.90 +0.89 +0.90 +0.90 +0.85 +0.85 +0.88 +0.89
  layers 8 and 9 have 63% of the variance of these predictions. Without both:
  66 supernodes left: r +0.33 (nothing frozen), r +0.31 (attention frozen), r +0.68 (both frozen)

currency (Tokyo -&gt; yen): r without layer 0, leaving out one more layer
  layer left out             1     2     3     4     5     6     7     8     9    10    11
  nothing frozen         +0.72 +0.72 +0.70 +0.70 +0.71 +0.71 +0.74 +0.71 +0.65 +0.69 +0.60
  attention frozen       +0.88 +0.87 +0.85 +0.85 +0.86 +0.85 +0.83 +0.86 +0.82 +0.84 +0.84
  both frozen            +0.92 +0.92 +0.90 +0.90 +0.90 +0.90 +0.88 +0.91 +0.89 +0.88 +0.87
  layers 7 and 11 have 41% of the variance of these predictions. Without both:
  85 supernodes left: r +0.64 (nothing frozen), r +0.79 (attention frozen), r +0.83 (both frozen)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**The 0.77 rests on two more layers.** Dropping one layer at a time, r stays between 0.64 and 0.84. But layers 8 and 9
together have 63% of the variance that is left on greater-than. Without both, r falls to 0.33 with nothing frozen, and
to 0.68 with both frozen. On Tokyo it falls less, from 0.70 to 0.64.

So "the graph is right except at layer 0" isn't what the data says. One correlation can't grade this graph, whichever
points you leave out: it reports on the few supernodes with the largest predictions. We need a number *per layer*.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The same three subsets on all eleven prompts: every supernode, without layer 0, and without the two layers that
dominate what's left.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        print(f"{'r(predicted, measured), attention free -> frozen':<28}")
        print(f"{'':<28}{'all':^18}{'without layer 0':^18}{'and two more layers':^20}")
        for name, res in tested.items():
            layers, pred = t.tensor([layer for layer, _ in res["keys"]]), res["predicted"]
            spread = (pred - pred[layers > 0].mean()) ** 2
            largest = sorted(range(1, 12), key=lambda layer: float(spread[layers == layer].sum()))[-2:]
            subsets = [layers >= 0, layers > 0, (layers > 0) & (layers != largest[0]) & (layers != largest[1])]
            pairs = [f"{pearson(pred[m], res['free'][m]):+.2f} -> {pearson(pred[m], res['frozen'][m]):+.2f}" for m in subsets]
            print(f"{res['task']:<14}{name:<14}{pairs[0]:^18}{pairs[1]:^18}{pairs[2]:^20}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">r(predicted, measured), attention free -&gt; frozen
                                   all         without layer 0  and two more layers 
greater-than  war 1732        +0.54 -&gt; -0.04    +0.77 -&gt; +0.78     +0.33 -&gt; +0.31   
greater-than  plan 1645       +0.39 -&gt; -0.01    +0.91 -&gt; +0.91     +0.57 -&gt; +0.53   
greater-than  siege 1856      +0.35 -&gt; +0.26    +0.88 -&gt; +0.86     +0.66 -&gt; +0.60   
greater-than  conflict 1762   +0.40 -&gt; -0.00    +0.84 -&gt; +0.84     +0.71 -&gt; +0.71   
greater-than  trip 1834       +0.21 -&gt; +0.13    +0.86 -&gt; +0.85     +0.43 -&gt; +0.42   
currency      Tokyo           +0.29 -&gt; +0.75    +0.70 -&gt; +0.85     +0.64 -&gt; +0.79   
currency      London          +0.05 -&gt; +0.67    +0.50 -&gt; +0.70     +0.18 -&gt; +0.41   
currency      Moscow          +0.43 -&gt; +0.91    -0.02 -&gt; +0.60     +0.21 -&gt; +0.69   
currency      Beijing         +0.42 -&gt; +0.87    +0.81 -&gt; +0.92     +0.28 -&gt; +0.69   
currency      Berlin          +0.79 -&gt; +0.59    +0.66 -&gt; +0.62     +0.33 -&gt; +0.31   
currency      Paris           +0.74 -&gt; +0.71    +0.66 -&gt; +0.62     +0.57 -&gt; +0.44   </pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**On greater-than,** freezing attention moves none of the five correlations by more than 0.02 once layer 0 is out.
**On the currency prompts,** a smaller effect of attention is left: Tokyo, London and Beijing still gain 0.11 to 0.20,
Moscow gains more than before, and the two ` euro` prompts still don't gain. So on some prompts the graph really does
miss where attention looks.

**Take out two more layers,** and the high values go too. With nothing frozen, the five greater-than correlations fall
from between 0.77 and 0.91 to between 0.33 and 0.71. Most of the currency prompts fall as well. On every prompt but
Moscow, a few large late predictions held the number up.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The graph's own world

Some of the graph's largest predictions are badly wrong. Either the graph is wrong about the model it was built from,
or that model is wrong about GPT-2. So run the *same* intervention, your `real_effect`, in both models, with attention
and LayerNorm frozen. Now only one difference is left: GPT-2 has its own MLPs, and the replacement model has
transcoders plus fixed errors.

`replacement_hooks` swaps the MLPs in, and `model.hooks` keeps them swapped while your function runs. The graph is a
linear approximation, so take small steps: a dose of 2%, and divide each effect by its dose.

We predict with the unpruned graph here, so that pruning can't be to blame. That changes the predictions a little: in the
full graph the features we pruned pass changes on too, and the prediction for `32` goes from −4.64 to −5.13.

**Make a prediction first:** sketch the plot of measured against predicted effect. Where do the replacement model's points
fall? Where do GPT-2's fall?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def replacement_hooks(
    model, transcoders: list[Transcoder], graph: Graph, layers: Sequence[int] | None = None
) -> list[tuple[str, Callable]]:
    """Hooks that swap MLPs for their transcoder plus this prompt's fixed error, at `layers` (default: all of them)."""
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

    layers = range(graph.n_layers) if layers is None else layers
    return [(f"blocks.{layer}.ln2.hook_normalized", read_input) for layer in layers] + [
        (f"blocks.{layer}.hook_mlp_out", swap_mlp) for layer in layers
    ]


if MAIN:
    if RUN_GPT2:
        own_world = {}
        print(f"{'everything frozen, effect / dose':<34}{'slope':>8}{'r':>8}{'largest miss':>15}")
        for name, (graph, keep, metric) in tasks.items():
            sets, everything = list(group_supernodes(graph, keep).values()), t.arange(graph.n_feat, device=device)
            predicted = t.tensor([predicted_effect(graph, everything, s) for s in sets])
            per_unit = lambda dose: real_effect(gpt2, transcoders, graph, sets, metric, (ATTENTION, LAYERNORM), dose).cpu() / dose
            with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, graph)):
                runs = {"replacement model, dose 2%": per_unit(0.02), "replacement model, dose 0.2%": per_unit(0.002)}
            runs["GPT-2, dose 2%"] = per_unit(0.02)
            own_world[name] = {"predicted": predicted, "keys": results[name]["keys"], "token_strs": graph.token_strs} | runs
            print(name)
            for label, measured in runs.items():
                print(f"  {label:<32}{slope(predicted, measured):>8.2f}{pearson(predicted, measured):>8.2f}{(measured - predicted).abs().max():>15.2f}")
        fig = utils.plot_own_world(own_world)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_two_models.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Follow the vertical lines from the grey squares to the blue points. A prediction is the graph's
*promise*: remove this, and the metric will move that much. What does the graph promise for the labelled supernodes, what
does its own model do, and what does GPT-2 do? Does GPT-2 break every promise?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">everything frozen, effect / dose     slope       r   largest miss
greater-than (1732 -&gt; 17__)
  replacement model, dose 2%          1.00    1.00           0.60
  replacement model, dose 0.2%        1.00    1.00           0.15
  GPT-2, dose 2%                      0.21    0.40           4.62
currency (Tokyo -&gt; yen)
  replacement model, dose 2%          0.97    1.00           0.27
  replacement model, dose 0.2%        1.00    1.00           0.10
  GPT-2, dose 2%                      0.16    0.52           6.80</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**The graph is right about its own world.** The replacement model sits on the diagonal: slope 1.00 on greater-than and
0.97 on Tokyo. The ReLUs are the only nonlinear part left, and each one that switches during the step adds an error. A
smaller step switches fewer: the largest miss on greater-than falls from 0.60 to 0.15.

**GPT-2 breaks some promises and keeps others.** For `32` the graph promises a change of 5, its own model delivers it, and
GPT-2 hardly moves. Other points with predictions near −1.7 lie close to the line.

Attention and LayerNorm can't explain this, because both are frozen in both models. Only the MLPs differ. A transcoder
is trained to match what an MLP *outputs*, and nothing trains it to match how that output *changes* when the input
moves. The error node can't help either: it's a constant. Two functions can meet at a point and have different slopes
there, and a graph is made of slopes.

That's why you wrote `real_effect` for GPT-2. Validate a graph in its own replacement model, and you'd report a
near-perfect score.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which promises does GPT-2 keep?

Divide what GPT-2 does by what the graph predicts. 1 means the promise is kept, and 0 means GPT-2 doesn't react.

**Make a prediction first:** will GPT-2 keep the graph's promises better for supernodes in early layers or in late
layers, or is it layer 0 against the rest? Sketch the ratio against the layer, from 0 to 11.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - draw the kept promises, layer by layer

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

This is the figure the lesson has been heading for, so draw it yourself.

- `kept_by_layer` returns, for each layer that has supernodes, the slope of GPT-2's effect on the prediction over that
  layer's supernodes (use `slope`), as a dict sorted by layer.
- `plot_kept_by_layer` draws on the axes it is given. Put the layer on the x-axis. Draw one dot per supernode at
  measured / predicted, larger for larger predictions, but only where the prediction is at least 0.1 in size: dividing
  by almost nothing gives noise. Add a bar at each layer's slope, but skip layers whose largest prediction is below
  0.2. Mark 1 and 0 with lines.

There's no test for the drawing. When you're done, compare it with ours, which is in the solution below. (Ours clips the
dots' ratios to [−1.1, 2.1], so that a few extreme ones don't stretch the axis.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def kept_by_layer(keys: list[tuple[int, int]], predicted: t.Tensor, measured: t.Tensor) -> dict[int, float]:
    """For every layer that has supernodes: the slope of measured on predicted effect over that layer's supernodes."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    layers = t.tensor([layer for layer, _ in keys])
    return {layer: slope(predicted[layers == layer], measured[layers == layer]) for layer in layers.unique().tolist()}
    # END SOLUTION


def plot_kept_by_layer(ax, keys: list[tuple[int, int]], predicted: t.Tensor, measured: t.Tensor) -> None:
    """Measured / predicted against the layer: a dot per supernode, and a bar at each layer's slope."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    layers = t.tensor([layer for layer, _ in keys])
    size, large = predicted.abs(), predicted.abs() >= 0.1
    aside = 0.09 * (t.arange(len(keys)) % 5 - 2)  # so that dots in one layer don't hide each other
    ratio = (measured / predicted).clamp(-1.1, 2.1)
    ax.scatter((layers + aside)[large], ratio[large], s=40 + 110 * size[large], color="#2a6f97", alpha=0.55, edgecolors="white")
    for layer, kept in kept_by_layer(keys, predicted, measured).items():
        if size[layers == layer].max() >= 0.2:
            ax.hlines(kept, layer - 0.38, layer + 0.38, color="#d9730d", lw=4, zorder=3)
    ax.axhline(1, color="black", lw=1, ls="--")
    ax.axhline(0, color="#adb5bd", lw=1)
    ax.set(xlabel="layer of the supernode", xticks=range(12), xlim=(-0.7, 11.7), ylim=(-1.2, 2.2))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_kept_by_layer(kept_by_layer)
# END HIDE

if MAIN:
    if RUN_GPT2:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True, constrained_layout=True)
        for ax, (name, world) in zip(axes, own_world.items()):
            plot_kept_by_layer(ax, world["keys"], world["predicted"], world["GPT-2, dose 2%"])
            ax.set_title(name)
            ax.text(-0.6, 1.04, "promise kept", fontsize=9)
            ax.text(11.6, 0.04, "GPT-2 doesn't react", ha="right", fontsize=9, color="#6c757d")
        axes[0].set_ylabel("GPT-2's effect / the graph's prediction")
        plt.show()
        for name, (graph, keep, _) in tasks.items():
            world, everything = own_world[name], t.arange(graph.n_feat, device=device)
            keys, predicted = world["keys"], world["predicted"]
            layers = t.tensor([layer for layer, _ in keys])
            direct = t.tensor([predicted_effect(graph, everything, s, propagate=False) for s in group_supernodes(graph, keep).values()])
            print(f"{name:<30}" + "".join(f"{layer:>6}" for layer in range(12)))
            print(f"  {'supernodes':<28}" + "".join(f"{int((layers == layer).sum()):>6}" for layer in range(12)))
            print(f"  {'largest |prediction|':<28}" + "".join(f"{predicted[layers == layer].abs().max():>6.2f}" for layer in range(12)))
            for label, effect in [("GPT-2 / prediction", world["GPT-2, dose 2%"]), ("direct edges / prediction", direct)]:
                print(f"  {label:<28}" + "".join(f"{x:>6.2f}" for x in kept_by_layer(keys, predicted, effect).values()))

# ! CELL TYPE: markdown
# ! FILTERS: [soln]
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_signature_result.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Solution</summary>

```python
SOLUTION
```

Our figure. Each blue dot is one supernode, larger for a larger prediction, and each orange bar is a layer's slope:

<img src="media/attribution_graphs_signature_result.png" width="1000">

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Describe the shape in one sentence. Is it "layer 0 against the rest"? And one value here
couldn't have come out differently: which one, and why?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_kept_by_layer` passed!
greater-than (1732 -&gt; 17__)        0     1     2     3     4     5     6     7     8     9    10    11
  supernodes                      12    12    12    12    10     8     5     5     2     3     1     1
  largest |prediction|          5.13  0.77  0.73  0.57  0.46  0.56  0.46  0.10  1.65  1.71  0.92  0.28
  GPT-2 / prediction            0.05  0.02  0.23  0.05  0.36  0.77  0.47 -0.90  1.41  1.14  1.25  1.00
  direct edges / prediction     0.03  0.05  0.05 -0.05  0.06  0.04  0.14  0.10  0.14  0.62  1.12  1.00
currency (Tokyo -&gt; yen)            0     1     2     3     4     5     6     7     8     9    10    11
  supernodes                      14    14    14    13    13    12     8     8     4     4     3     1
  largest |prediction|          6.64  0.54  0.81  0.64  0.29  0.48  0.58  1.19  0.45  1.12  1.02  1.19
  GPT-2 / prediction            0.12  0.01  0.07  0.24  0.33  0.34  0.53  0.66  0.24  1.18  0.80  1.00
  direct edges / prediction     0.19  0.09  0.09  0.03  0.29  0.38  0.63  0.89  0.79  0.98  1.65  1.00</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**GPT-2 keeps the graph's promises only near the output.** On greater-than, it delivers between 2% and 36% of what the
graph promises for layers 0 to 4, where 58 of the 83 supernodes are, and between 100% and 141% from layer 8 on. Tokyo
has the same shape with a rougher middle: layer 7 gets 66%, layer 8 only 24%, and the last three between 80% and 118%.

**Layer 0 was the first suspect, not the culprit.** Layers 1 to 4 are just as bad. The correlations and the last
figure hid that, because their predictions are small. Layer 0 stood out because it has the *largest* wrong
predictions.

Two warnings about the right-hand side. The last value is fixed in advance: after layer 11's MLP comes only the final
LayerNorm, and it's frozen here. And some late promises are easier to keep, because direct edges to the metric carry much
of them, and no later MLP can disturb those. The last row gives the slope you'd get from the direct edges alone: 0.62 for
layer 9 and 1.12 for layer 10 on greater-than. For layer 8 it's only 0.14, against 1.41 in GPT-2. So most of layer 8's
effect reaches the metric through later MLPs, in GPT-2 as in the graph. That's evidence for an important indirect part,
but it's two supernodes and one net effect: GPT-2 could get there by other routes than the graph's edges.

(Layer 7 on greater-than has no bar: its largest prediction is 0.10, so its ratio means nothing.)
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why only near the output?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what could make early layers worse?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

No code this time. Both models get the same write subtracted, and only their MLPs differ. Write down at least **two**
explanations that would both produce the staircase you drew. Then find an experiment for which they predict different
results. Two tools can help: the `layers` argument of `replacement_hooks`, and the fact that you can subtract a vector at
any layer you like.

<details>
<summary>Hint</summary>

A write from layer 0 can pass through eleven stand-in MLPs, one from layer 9 through two. Is it the number of
stand-ins that matters, or one in particular? And do layer 0 and layer 9 differ in anything other than their place?
</details>

<details>
<summary>Answer - three explanations and two experiments</summary>

- **It adds up.** Every transcoder answers a change a little differently from its MLP, and an early write meets more
  of them.
- **One bad stand-in.** A single transcoder is badly wrong about changes, and most early paths go through it.
- **Early features are different.** They write in directions that the later transcoders handle badly.

*Experiment 1: go from one model to the other, one MLP at a time.* If the errors add up, every order loses a little at
many swaps. If one transcoder is to blame, the slope drops when that layer is swapped, and only then.

*Experiment 2: let one write enter at different layers.* If the place decides, the ratio climbs with the layer it
enters at. If the write decides, the ratio stays where it was.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `put_back`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Experiment 1. Start from the replacement model, with a transcoder in every layer, and give GPT-2's own MLPs back at
the layers of `order`, one after the other, keeping the earlier ones. Before the first swap and after each one,
measure `sets` with a small dose and everything frozen, and record the `slope` of the effect per unit of dose on
`predicted`. Return `len(order) + 1` slopes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def put_back(
    model, transcoders, graph: Graph, sets: list[list[int]], predicted: t.Tensor, metric_fn: Callable,
    order: Sequence[int], dose: float = 0.02,
) -> list[float]:
    """Slope of `sets` in the replacement model, then with GPT-2's own MLPs back at order[:1], order[:2], ..."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    slopes = []
    for k in range(len(order) + 1):
        stand_ins = [layer for layer in range(graph.n_layers) if layer not in order[:k]]
        with model.hooks(fwd_hooks=replacement_hooks(model, transcoders, graph, stand_ins)):
            effect = real_effect(model, transcoders, graph, sets, metric_fn, (ATTENTION, LAYERNORM), dose).cpu() / dose
        slopes.append(slope(predicted, effect))
    return slopes
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_put_back(put_back, replacement_hooks, Graph, Transcoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`replacement_hooks(model, transcoders, graph, layers)` puts transcoders at `layers` only. So after `k` swaps, `layers`
is every layer that isn't in `order[:k]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now use it on the layer-0 supernodes, whose writes have the most MLPs ahead of them. Put the MLPs back from the bottom
(1, 2, 3, …) and from the top (11, 10, 9, …), and also each one on its own.

**Make a prediction first:** both orders start at 1.00 and end at GPT-2's 0.05. Draw both curves. Will a layer cost
the same in both?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        swaps = {}
        for name, (graph, keep, metric) in tasks.items():
            at_0 = t.tensor([layer == 0 for layer, _ in own_world[name]["keys"]])
            sets = [s for (layer, _), s in group_supernodes(graph, keep).items() if layer == 0]
            run = lambda order: put_back(gpt2, transcoders, graph, sets, own_world[name]["predicted"][at_0], metric, order)
            swaps[name] = {
                "from the bottom: 1, 2, 3, ...": run(range(1, 12)),
                "from the top: 11, 10, 9, ...": run(range(11, 0, -1)),
                "alone": [run([layer])[1] for layer in range(1, 12)],
            }
            print(f"{name}\n  {'own MLPs so far':<32}" + "".join(f"{k:>6}" for k in range(12)))
            for label in list(swaps[name])[:2]:
                print(f"  {label:<32}" + "".join(f"{x:>6.2f}" for x in swaps[name][label]))
            print(f"  {'only this one':<38}" + "".join(f"{f'L{layer}':>6}" for layer in range(1, 12)))
            print(f"  {'':<38}" + "".join(f"{x:>6.2f}" for x in swaps[name]["alone"]))
        fig = utils.plot_put_back(swaps)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_put_back.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than (1732 -&gt; 17__)
  own MLPs so far                      0     1     2     3     4     5     6     7     8     9    10    11
  from the bottom: 1, 2, 3, ...     1.00  0.86  0.60  0.41  0.29  0.14  0.10  0.08  0.08  0.06  0.04  0.05
  from the top: 11, 10, 9, ...      1.00  1.27  1.15  0.86  0.70  0.50  0.33  0.17  0.05 -0.06 -0.00  0.05
  only this one                             L1    L2    L3    L4    L5    L6    L7    L8    L9   L10   L11
                                          0.86  0.84  0.84  0.87  0.69  0.67  0.80  0.89  0.80  0.89  1.27
currency (Tokyo -&gt; yen)
  own MLPs so far                      0     1     2     3     4     5     6     7     8     9    10    11
  from the bottom: 1, 2, 3, ...     0.97  1.09  0.79  0.64  0.52  0.45  0.36  0.30  0.27  0.22  0.20  0.12
  from the top: 11, 10, 9, ...      0.97  0.65  0.51  0.42  0.45  0.41  0.31  0.25  0.22  0.16  0.10  0.12
  only this one                             L1    L2    L3    L4    L5    L6    L7    L8    L9   L10   L11
                                          1.09  0.81  0.97  0.88  0.91  0.78  0.79  1.11  0.81  0.84  0.65</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**No single MLP does it.** Put back any one MLP alone, and at least 0.65 of the slope is left on both prompts. The gap
only opens when several are back.

**What a layer costs depends on the order.** Put MLPs 6 to 11 back last, and on greater-than they take the slope from
0.14 to 0.05, a loss of 0.09. Put them back first, and they take it from 1.00 to 0.33, a loss of 0.67. Both numbers
are right: once the lower MLPs are real, little of the promised effect gets through to the upper ones, so there's
little left to lose. A sentence like "MLP 5 is responsible for 15% of the gap" has no answer without an order.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Distance or direction?

Every curve so far followed the writes of layer 0. So "early features write something that transcoders handle badly"
is still alive. Experiment 2 decides it: take one fixed vector and subtract it after the MLP of layer 0, or of layer
1, and so on, in both models.

We use two writes on greater-than: that of `32` at layer 0, one of the worst predictions, and that of the last ` 17` at
layer 8, one of the best. Then the layer-0 write on the year or the city of each of the eleven prompts.

**Make a prediction first:** what will happen to the bad write when it enters at layer 6? And to the good write when
it enters at layer 0?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def effect_by_entry(model, graph: Graph, write: t.Tensor, pos: int, metric_fn: Callable, layers: Sequence[int], dose: float = 0.02) -> t.Tensor:
    """Metric change per unit of dose when `write` is subtracted at `pos` after the MLP of each of `layers`, everything frozen."""

    def subtract(act, hook):
        act = act.clone()
        act[layers.index(hook.layer()), pos] -= dose * write  # one copy of the prompt per entry layer
        return act

    with t.no_grad():
        clean, cache = model.run_with_cache(graph.tokens, names_filter=lambda name: name.endswith((ATTENTION, LAYERNORM)))
        hooks = [(name, lambda act, hook: cache[hook.name].expand_as(act)) for name in cache]
        hooks += [(f"blocks.{layer}.hook_mlp_out", subtract) for layer in layers]
        out = model.run_with_hooks(graph.tokens.expand(len(layers), -1), fwd_hooks=hooks)
        return ((metric_fn(out) - metric_fn(clean)) / dose).cpu()


def kept_by_entry(graph: Graph, write: t.Tensor, pos: int, metric_fn: Callable, layers: Sequence[int]) -> list[float]:
    """GPT-2's effect divided by the replacement model's, for each entry layer."""
    with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, graph)):
        promised = effect_by_entry(gpt2, graph, write, pos, metric_fn, layers)
    return (effect_by_entry(gpt2, graph, write, pos, metric_fn, layers) / promised).tolist()


if MAIN:
    if RUN_GPT2:
        entry_layers = list(range(9))
        entries = {}
        for layer, pos in [(0, year_pos), (8, last_pos)]:
            write = supernode_write(transcoders, gt_graph, gt_groups[(layer, pos)])
            label = f"write of layer {layer} on {gt_graph.token_strs[pos]!r}"
            entries[label] = kept_by_entry(gt_graph, write, pos, greater_than_metric, entry_layers)
        by_prompt = {}
        for name, res in tested.items():
            pos = res["graph"].token_strs.index(prompts[name][2])
            by_prompt[name] = kept_by_entry(res["graph"], res["key_write"], pos, res["metric"], entry_layers)
        print(f"{'GPT-2 / replacement model, write enters at layer':<50}" + "".join(f"{layer:>6}" for layer in entry_layers))
        for label, kept in [*entries.items(), *((f"layer-0 write, {name}", kept) for name, kept in by_prompt.items())]:
            print(f"{label:<50}" + "".join(f"{x:>6.2f}" for x in kept))
        fig = utils.plot_entry(entries, by_prompt, {name: res["task"] for name, res in tested.items()})
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_entry.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">GPT-2 / replacement model, write enters at layer       0     1     2     3     4     5     6     7     8
write of layer 0 on '32'                            0.10  0.15  0.22  0.32  0.59  0.62  0.90  0.95  0.92
write of layer 8 on ' 17'                           0.11  0.30  0.32  0.46  0.65  0.91  1.06  1.32  1.39
layer-0 write, war 1732                             0.10  0.15  0.21  0.31  0.59  0.60  0.90  0.94  0.92
layer-0 write, plan 1645                            0.08  0.14  0.04  0.25  0.37  0.27  0.57  0.63  0.65
layer-0 write, siege 1856                           0.20  0.31  0.42  0.67  0.75  0.71  0.90  0.90  1.00
layer-0 write, conflict 1762                        0.17  0.24  0.37  0.54  0.71  0.68  0.80  0.85  0.77
layer-0 write, trip 1834                           -0.03  0.03 -0.00 -0.06  0.31  0.50  0.90  0.96  0.99
layer-0 write, Tokyo                                0.33  0.34  0.37  0.37  0.39  0.47  0.54  0.59  0.52
layer-0 write, London                               0.43  0.54  0.50  0.59  0.66  0.80  0.87  0.88  0.87
layer-0 write, Moscow                               0.40  0.42  0.55  0.60  0.70  0.92  1.03  0.94  0.77
layer-0 write, Beijing                              0.64  0.56  0.61  0.62  0.65  0.82  0.95  0.93  0.73
layer-0 write, Berlin                               0.19  0.28  0.33  0.55  0.41  0.39  0.41  0.34  0.06
layer-0 write, Paris                                0.21  0.20  0.14  0.21  0.20  0.22  0.25  0.25  0.22</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**On greater-than, the place decides.** The bad write turns good: GPT-2 delivers 0.10 of what the replacement model
does when `32`'s write enters at layer 0, 0.59 at layer 4, and 0.90 at layer 6. The good write turns bad: 1.39 at its
home in layer 8, and 0.11 at layer 0. The same
vector is predicted well or badly depending on where it enters.

This speaks against a tempting reading of your staircase. In [8.1], MLPs 8 to 11 did the comparison, and in [8.4] a
published circuit failed until MLP 0 was added. So you could think: "the graph understands the comparison, but not how the
year is read". But layer 8's own write is predicted just as badly when it enters at layer 0. What it says hasn't changed,
only how much of GPT-2 it still has to pass through.

**It isn't a law.** All five greater-than prompts climb, but they are one sentence. London, Moscow and Beijing climb
too, to between 0.87 and 1.03 at layer 6. Tokyo climbs only from 0.33 to 0.54. Paris stays near 0.2 wherever its write
enters. Berlin rises to 0.55 at layer 3 and falls back to 0.06. On the two ` euro` prompts something other than
distance is wrong, and none of our experiments says what.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One supernode, seven answers

Back to the introduction: the graph says that removing `32` at layer 0 costs the metric 4.64, and GPT-2 says 0.35. You
now know several things that differ between the two. Measure `32`, and the last ` 17` at layer 0, in seven ways:

1. the graph's linear prediction, and the same prediction with the `floor`;
2. the replacement model, with attention and LayerNorm frozen, at full removal;
3. GPT-2 with both frozen, with only one of them frozen, and with nothing frozen.

**Make a prediction first:** which step will shrink the effect of `32` by the largest factor: the floor, GPT-2's own
MLPs, or letting attention and LayerNorm react?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

WORLDS = {
    "both frozen": (ATTENTION, LAYERNORM),
    "LayerNorm frozen": (LAYERNORM,),
    "attention frozen": (ATTENTION,),
    "nothing frozen": (),
}

if MAIN:
    if RUN_GPT2:
        answers = {}
        for key in [(0, year_pos), (0, last_pos)]:
            args = (gpt2, transcoders, gt_graph, [gt_groups[key]], greater_than_metric)
            with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, gt_graph)):
                in_replacement = real_effect(*args, freeze=(ATTENTION, LAYERNORM)).item()
            answers[f"layer 0 on {gt_graph.token_strs[key[1]]!r} (pos {key[1]})"] = {
                "graph": predicted_effect(gt_graph, gt_keep, gt_groups[key]),
                "graph with floor": predicted_effect(gt_graph, gt_keep, gt_groups[key], floor=True),
                "replacement model": in_replacement,
            } | {f"GPT-2, {world}": real_effect(*args, freeze=freeze).item() for world, freeze in WORLDS.items()}
        print(f"{'':<26}" + "".join(f"{name:>28}" for name in answers))
        for label in next(iter(answers.values())):
            print(f"{label:<26}" + "".join(f"{runs[label]:>+28.2f}" for runs in answers.values()))
        fig = utils.plot_answers(answers)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_answers.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                               layer 0 on '32' (pos 8)   layer 0 on ' 17' (pos 12)
graph                                            -4.64                       -2.73
graph with floor                                 -2.32                       -1.53
replacement model                                -2.31                       -1.44
GPT-2, both frozen                               -0.63                       +0.03
GPT-2, LayerNorm frozen                          -1.70                       -4.05
GPT-2, attention frozen                          +0.55                       +2.19
GPT-2, nothing frozen                            -0.35                       -0.72</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - does the split work for both supernodes?** The last four rows are a small factorial experiment. Suppose
attention and LayerNorm react independently, so that their contributions add up. Using only the first three of those
rows, work out by hand what "nothing frozen" would then be, for each supernode. Then run the cell below.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        for name, runs in answers.items():
            both, ln, attention, nothing = (runs[f"GPT-2, {world}"] for world in WORLDS)
            added_up = ln + attention - both
            print(f"{name}: added up {added_up:+.2f}, measured {nothing:+.2f}, interaction {nothing - added_up:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer 0 on '32' (pos 8): added up -0.52, measured -0.35, interaction +0.16
layer 0 on ' 17' (pos 12): added up -1.89, measured -0.72, interaction +1.17</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**For the last ` 17`, the pieces don't add up.** With both frozen, the effect is +0.03. Let only attention react, and
it's −4.05. Let only LayerNorm react, and it's +2.19. Added up, that would make −1.89 with nothing frozen, and GPT-2
gives −0.72. The missing +1.17 is an *interaction*: how LayerNorm reacts depends on what attention did. So you can't
split −0.72 into "attention's part" and "LayerNorm's part". Two more things follow.

- **+0.03 doesn't mean the features do nothing.** Large pushes in opposite directions can cancel. To tell "no effect" from
  "cancelled", you'd have to block the routes one by one.
- **The right sign isn't confirmation.** The graph's −2.73 and GPT-2's −0.72 agree on the direction, and on nothing else.

**For `32`,** the interaction is smaller, +0.16, and the figure reads like a clean split. The next question checks it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - is 2 × 3.7 × 1.8 the answer?** Read the bars for `32` from left to right. The floor halves the pruned graph's
prediction (−4.64 to −2.32), and removing `32` in the replacement model gives almost the same (−2.31). GPT-2's own MLPs
shrink that by a factor of 3.7 (to −0.63), and letting attention and LayerNorm react takes another 1.8 (to −0.35).
Multiply the three, and you have the introduction's factor of thirteen. But you swapped MLPs in two orders before, and a
layer's share changed.

So take the three changes between the replacement model and GPT-2 in every order: transcoders become GPT-2's own MLPs, a
tiny step becomes a full removal, and attention and LayerNorm come alive. The cell below does this for `32` in all six
orders. Guess first: will the MLPs' factor be 3.7 in all of them?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        CHANGES = ["own MLPs", "full removal", "nothing frozen"]
        per_unit = {}
        for own_mlps in [False, True]:
            swaps_in = [] if own_mlps else replacement_hooks(gpt2, transcoders, gt_graph)
            for dose in [0.02, 1.0]:
                for freeze in [(ATTENTION, LAYERNORM), ()]:
                    with gpt2.hooks(fwd_hooks=swaps_in):
                        effect = real_effect(gpt2, transcoders, gt_graph, [gt_groups[(0, year_pos)]], greater_than_metric, freeze, dose)
                    per_unit[(own_mlps, dose == 1.0, freeze == ())] = effect.item() / dose
        first, last = per_unit[(False, False, False)], per_unit[(True, True, True)]
        print(f"'32' at layer 0, effect per unit of dose: from {first:+.2f} (transcoders, 2% step, everything frozen) to {last:+.2f} (GPT-2)")
        for order in permutations(range(3)):
            state, value, steps = [False] * 3, first, []
            for change in order:
                state[change] = True
                after = per_unit[tuple(state)]
                steps.append(f"{CHANGES[change]} {f'/ {value / after:.1f}' if value * after > 0 else 'flips the sign'}")
                value = after
            print("  " + "".join(f"{k}. {step:<32}" for k, step in enumerate(steps, start=1)).rstrip())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'32' at layer 0, effect per unit of dose: from -5.05 (transcoders, 2% step, everything frozen) to -0.35 (GPT-2)
  1. own MLPs / 9.9                  2. full removal / 0.8              3. nothing frozen / 1.8
  1. own MLPs / 9.9                  2. nothing frozen / 1.1            3. full removal / 1.3
  1. full removal / 2.2              2. own MLPs / 3.7                  3. nothing frozen / 1.8
  1. full removal / 2.2              2. nothing frozen / 1.4            3. own MLPs / 4.8
  1. nothing frozen flips the sign   2. own MLPs flips the sign         3. full removal / 1.3
  1. nothing frozen flips the sign   2. full removal flips the sign     3. own MLPs / 4.8</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Three starting numbers are easy to mix up. The *full* graph predicts −5.13 for `32`. The replacement model answers a 2%
step with −5.05 per unit of dose, a little less because a few ReLUs switch even then: that's where this table starts.
And the introduction's −4.64 comes from the *pruned* graph.

The figure's story is close to one row: the full removal takes 2.2, the MLPs 3.7, and freeing the rest 1.8. Swap the
MLPs first, and they take 9.9, while the full removal makes the effect slightly *larger* instead of halving it. Neither
is the true split: what a full removal does depends on which MLPs respond to it. And if you let attention and LayerNorm
react first, the sign flips, and the whole gap no longer splits into factors.

Nor can you put the 2.2 down to the floor. The floored prediction matches the replacement model (−2.32 and −2.31), but
one comes from the pruned graph and the other from the full model, where a removal can also switch new features on.
Differences like these can cancel.

**What holds in every order that has factors: the MLPs' is the largest, between 3.7 and 9.9.** That's what you can report.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Did the graph find features that matter?

Most of the graph's *numbers* are wrong about GPT-2. Did it at least pick the right features? Do its supernodes matter
more than features it threw away? The usual control is a random set of the same number of features from the same
layer. It's too easy, for two reasons:

- its features are spread over the prompt, while a supernode sits on one token, often the one that decides the answer;
- the features a graph keeps are the most active ones, so a supernode pushes much harder on the residual stream.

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

These are the nearest *available* features, not equal ones: the graph has often taken the most active ones already.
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
Your `dose` argument makes the push equal: scale each control so that its total write is exactly as long as its
supernode's. The code below runs three controls on the supernodes that have one, from the loosest to the strictest.

**Make a prediction first:** supernodes move the metric 30 times (greater-than) and 17 times (Tokyo) as much as random
features from anywhere in the layer. How much of that factor is left when the control sits at the same site and pushes
equally hard?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def control_ladder(
    model, transcoders, graph: Graph, keep: t.Tensor, metric_fn: Callable, seed: int = 0
) -> tuple[dict[str, t.Tensor], t.Tensor]:
    """|metric change| of every supernode that has a control at its site and of three controls for each of them, and
    the dose that gives each control the same push as its supernode."""
    groups = group_supernodes(graph, keep)
    matched = {key: control for key, control in matched_control(graph, groups).items() if control is not None}
    gen = t.Generator().manual_seed(seed)
    anywhere = []
    for layer, pos in matched:
        pool = sorted(set((graph.feat_layer == layer).nonzero().squeeze(-1).tolist()) - set(keep.tolist()))
        anywhere.append([pool[i] for i in t.randperm(len(pool), generator=gen)[: len(groups[(layer, pos)])].tolist()])
    supernodes, controls = [groups[key] for key in matched], list(matched.values())
    length = lambda features: float(supernode_write(transcoders, graph, features).norm())
    same_push = [length(s) / length(c) for s, c in zip(supernodes, controls)]
    run = lambda sets, dose=1.0: real_effect(model, transcoders, graph, sets, metric_fn, dose=dose).abs().cpu()
    effects = {
        "graph supernode": run(supernodes),
        "random, same layer": run(anywhere),
        "same site, nearest activation": run(controls),
        "same site, equal push": run(controls, same_push),
    }
    return effects, t.tensor(same_push)


def bootstrap_ratio(x: t.Tensor, y: t.Tensor, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """mean(x) / mean(y) with a 95% interval, resampling supernodes (the same ones in x and y)."""
    idx = t.randint(len(x), (n_boot, len(x)), generator=t.Generator().manual_seed(seed))
    lo, hi = t.quantile(x[idx].mean(1) / y[idx].mean(1), t.tensor([0.025, 0.975])).tolist()
    return float(x.mean() / y.mean()), lo, hi


if MAIN:
    if RUN_GPT2:
        ladders = {}
        for name, task in tasks.items():
            ladders[name], doses = control_ladder(gpt2, transcoders, *task)
            supernode = ladders[name]["graph supernode"]
            print(f"{name}: {len(supernode)} supernodes have a control at their site")
            print(f"  a supernode pushes {doses.median():.1f} times as hard as its nearest control (median; largest {doses.max():.1f})")
            for control, effects in list(ladders[name].items())[1:]:
                ratio, lo, hi = bootstrap_ratio(supernode, effects)
                wins, p = (supernode > effects).float().mean(), wilcoxon(supernode, effects).pvalue
                print(f"  against '{control}': {ratio:4.1f} times the average effect [{lo:.1f}, {hi:.1f}], "
                      f"larger in {wins:.0%} of pairs (Wilcoxon p = {p:.2g})")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than (1732 -&gt; 17__): 71 supernodes have a control at their site
  a supernode pushes 3.5 times as hard as its nearest control (median; largest 21.0)
  against 'random, same layer': 30.3 times the average effect [16.1, 52.5], larger in 89% of pairs (Wilcoxon p = 4.1e-12)
  against 'same site, nearest activation':  6.4 times the average effect [3.7, 10.9], larger in 82% of pairs (Wilcoxon p = 2.9e-09)
  against 'same site, equal push':  1.5 times the average effect [0.9, 2.4], larger in 51% of pairs (Wilcoxon p = 0.94)
currency (Tokyo -&gt; yen): 94 supernodes have a control at their site
  a supernode pushes 2.8 times as hard as its nearest control (median; largest 46.5)
  against 'random, same layer': 17.2 times the average effect [10.3, 27.9], larger in 94% of pairs (Wilcoxon p = 2.7e-15)
  against 'same site, nearest activation':  6.8 times the average effect [4.7, 9.7], larger in 81% of pairs (Wilcoxon p = 6e-12)
  against 'same site, equal push':  2.1 times the average effect [1.4, 2.9], larger in 65% of pairs (Wilcoxon p = 0.0017)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Against random features from the layer, supernodes look 30 times stronger on greater-than and 17 times on Tokyo. Take
the nearest features at the same site instead, and that falls to 6 or 7 times. "Nearest" isn't near, though: a
supernode typically pushes 3.5 times as hard as its control on greater-than and 2.8 times on Tokyo, with extremes of
21 and 46.

So give the control a larger dose until it pushes equally hard. **On greater-than, no clear advantage is left.** The
supernode wins 51% of pairs, a coin flip. Its average effect is 1.5 times as large, but the interval of 0.9 to 2.4
includes 1. It includes a real advantage too, so this isn't proof of none. **On Tokyo a modest advantage survives:**
65% of pairs, and twice the average effect. One caution: a control at 21 or 46 times its natural strength is far
outside anything GPT-2 produces.

Most of the headline number was the size of the push. Finding the features that push hardest is part of what influence
is for, but "30 times more than random" doesn't show that the graph found the right *directions*.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Type a prompt and a metric, build its graph, and test every supernode in GPT-2. It works best when GPT-2 gets the prompt
right and there is one clear wrong answer to compare with (the `foil`). Keep the prompt short: the graph's size grows with
the number of tokens.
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
        r_free, r_frozen, (lo, hi) = agreement_shift(*(res[k][res["above_0"]] for k in ["predicted", "free", "frozen"]))
        print(f"without layer 0:      {r_free:+.2f}, frozen {r_frozen:+.2f}, shift {r_frozen - r_free:+.2f} [{lo:+.2f}, {hi:+.2f}]")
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
without layer 0:      -0.30, frozen +0.50, shift +0.79 [+0.41, +1.13]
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

This is the indirect object identification (IOI) task from [1.4.1], and here attention *is* a large part of the story.
With layer 0 or without it, the graph's predictions are useless until attention is frozen: the shift is +0.78 with
layer 0 and +0.79 without. That fits what you know about the task. GPT-2 solves it with heads that look for the
repeated name and copy the other one. Remove the features of a name, and those heads look somewhere else, which this
graph has no edge for.

The early promises are broken here too: the graph says −5.63 for ` Mary`, and GPT-2 says −0.13, or −0.86 with attention
frozen.

Try a prompt whose answer depends less on where attention looks, such as a word completion (`" The Eiffel Tow"` with
`"er"` against `"n"`), and guess first how large the shift will be without layer 0.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- **A graph makes numerical predictions, so test them on the model it claims to describe.** In its own replacement model,
  small steps come out right by construction.
- **One correlation can be a verdict on a few points.** Freezing attention seemed to ruin the greater-than
  predictions, until you left out layer 0. Then r = 0.77 looked like a good graph, until you left out layers 8 and 9
  as well. Leave parts out, then ask the question *per part*.
- **Which promises does GPT-2 keep?** Redraw your figure from memory. Then say which experiment ruled out "one bad
  transcoder", which one spoke against "early features are special", and on which prompts that second one didn't work.
- **Shares depend on the order.** MLPs 6 to 11 account for 0.09 of the gap or for 0.67 of it, depending on when you
  swap them. For `32`, the factor between the graph and GPT-2 splits differently in each order. In every order with a
  split, GPT-2's own MLPs are the largest factor, 3.7 to 9.9, and that's the robust part. For the last ` 17`,
  attention and LayerNorm interact, and no split makes sense.
- **"30 times more than random" can be all push.** Against a control at the same site that pushes equally hard,
  greater-than's supernodes had no clear advantage, and Tokyo's had a modest one.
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
prediction in GPT-2 and in the graph's own replacement model. We ran six more experiments, each changing one thing, and we
haven't shown you any of them. Before you see them, predict them.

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

Questions 2 to 6 use GPT-2. If you skipped Parts 2 and 3 because you have no GPU, answer them from the expected outputs
above. The key runs at the end then rerun only Q1.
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

## Q2. The last three MLPs back &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You put GPT-2's own MLPs back into the replacement model and followed the layer-0 supernodes:
their slope fell from 1.00 to 0.05.

**This question changes.** You follow greater-than's *layer-8* supernodes instead, which start at a slope of 1.02 with
transcoders in every layer. And you put back only the MLPs of layers 9, 10 and 11. Everything is frozen and the dose
is 2%, as before.

```diff
- put_back(gpt2, transcoders, gt_graph, layer_0_sets, layer_0_predictions, greater_than_metric, range(1, 12))
+ put_back(gpt2, transcoders, gt_graph, layer_8_sets, layer_8_predictions, greater_than_metric, [9, 10, 11])
```

The last of the four slopes is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.6 | 0.6 to 0.85 | 0.85 to 1.2 | 1.2 or more |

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

## Q4. A smaller step in GPT-2 &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** With attention and LayerNorm frozen and a 2% dose, GPT-2's effects had a slope of 0.21 on the graph's
predictions, over all the greater-than supernodes. In the replacement model, a step ten times smaller brought the effects
closer to the line.

**This question changes.** You take the step ten times smaller in GPT-2.

```diff
- real_effect(gpt2, transcoders, gt_graph, sets, greater_than_metric, (ATTENTION, LAYERNORM), 0.02) / 0.02
+ real_effect(gpt2, transcoders, gt_graph, sets, greater_than_metric, (ATTENTION, LAYERNORM), 0.002) / 0.002
```

The slope is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.5 | 0.5 to 0.7 | 0.7 to 0.9 | 0.9 or more |

## Q5. Half a removal &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Remove the last ` 17`'s layer-0 supernode in the *replacement model* with everything frozen. A 2%
dose, divided by the dose, gives almost exactly what the graph predicts. Removing it fully gives −1.44, which is 0.53
of the pruned graph's −2.73.

**This question changes.** You remove half of it, and divide the effect by the dose as usual.

```diff
  with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, gt_graph)):
-     real_effect(gpt2, transcoders, gt_graph, [gt_groups[(0, last_pos)]], greater_than_metric, (ATTENTION, LAYERNORM), dose=1.0)
+     real_effect(gpt2, transcoders, gt_graph, [gt_groups[(0, last_pos)]], greater_than_metric, (ATTENTION, LAYERNORM), dose=0.5) / 0.5
```

As a fraction of the pruned graph's −2.73, that is:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.62 | 0.62 to 0.9 | 0.9 or more |

## Q6. Four writes on `32` &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 6 points

**From the lesson.** You took `32`'s layer-0 write and let it enter at layers 0 to 8. At each one, you divided GPT-2's
effect by the replacement model's.

**This question changes.** You take what two *other* supernodes on `32` write, those of layers 1 and 4, and let each
enter at two layers:

- **A**: the layer-4 write enters at layer 5
- **B**: the layer-4 write enters at layer 0
- **C**: the layer-1 write enters at layer 8
- **D**: the layer-1 write enters at layer 4

```diff
- kept_by_entry(gt_graph, layer_0_write, year_pos, greater_than_metric, range(9))
+ kept_by_entry(gt_graph, layer_4_write, year_pos, greater_than_metric, [5, 0])
+ kept_by_entry(gt_graph, layer_1_write, year_pos, greater_than_metric, [8, 4])
```

Order A, B, C and D by GPT-2's effect divided by the replacement model's, smallest first, with `=` for two within 0.05
of each other. Write it like `A < B < C = D`.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the
interval above it.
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
    "Q6": "",  # e.g. "A < B < C = D": smallest ratio first, = for a tie within 0.05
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
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key
and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("b", points=2),
        "Q2": Interval("e", points=3),
        "Q3": Interval("c", points=3),
        "Q4": Interval("a", points=3),
        "Q5": Interval("d", points=3),
        "Q6": Ranking("B < D < A < C"),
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
1.716 × 0.5³ = 0.215, and `France -> subject-router` also carries a share of the shortcut and a distractor. The
gradient grows like $\alpha^3$ along the path, so its value in the middle is far below its average. Sixteen steps get
within 0.002 of the exact integral (0.516); one step gets just over half of it. If you chose d, you assumed the path's
effect was linear in the gates.
</details>

<details>
<summary>Reveal - Q2: the last three MLPs back</summary>

**Answer: e (1.41), the same as in GPT-2.** A layer-8 write enters after MLP 8, so only MLPs 9, 10 and 11 can react to
it. Put those three back, and for this write the model *is* GPT-2, where your figure had layer 8 at 1.41. The other
eight transcoders never see the change. (Put back MLPs 1 to 8 instead, and the slope stays at 1.02.) If you chose a, b
or c, you carried over the fall you saw for layer 0. If you chose d, you may have thought that three of eleven MLPs
can't do much.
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
<summary>Reveal - Q4: a smaller step in GPT-2</summary>

**Answer: a (0.21, the same as before).** A smaller step removes one kind of error: ReLUs that switch during the step.
That was the only kind left in the replacement model. In GPT-2 the gap has another cause. Its MLPs have other slopes
than the transcoders, and a slope doesn't change when you look at it through a smaller step. If you chose d or e, you
took the graph for a linear approximation of GPT-2. It's a linear approximation of the replacement model.
</details>

<details>
<summary>Reveal - Q5: half a removal</summary>

**Answer: d (0.75).** In the replacement model with everything frozen, only the ReLUs are nonlinear. At a 2% dose
hardly any of them switch, and you get almost the whole prediction (0.97). At full removal many features have hit zero
and can't fall further, and about half is left. At half the dose, only the features that would have lost more than
twice their activation hit the floor. Here the half-dose result lies between the two extremes. Opposite readout signs can break that pattern. If you chose c, you took the floor to be all or
nothing: 0.53 is the value for a full removal. If you chose e, you forgot the floor. If you chose a or b, you were
thinking of GPT-2.
</details>

<details>
<summary>Reveal - Q6: four writes on 32</summary>

**Answer: B < D < A < C** (0.19, 0.30, 0.81 and 1.07). **The order is that of the layer the write enters at:** 0, 4,
5, 8. Which supernode it came from matters much less. If you put the layer-1 writes, C and D, below the layer-4
writes, you went by where a write was born, and not by how many MLPs it still has to pass. The jump from D to A also
shows the limit of the rule: one layer further along takes the ratio from 0.30 to 0.81, but the write changed too. For
the layer-1 write itself, layer 5 gives 0.52.
</details>

## What this quiz tested

- **Q1** checks that you know what the IG integral averages over, and why one step isn't enough for a deep path.
- **Q2** asks which MLPs a change can reach.
- **Q3** asks which of the graph's assumptions can matter at a given place in the model.
- **Q4** asks which of the graph's errors a smaller step can remove.
- **Q5** asks whether you know what the floor does between a tiny step and a full removal.
- **Q6** asks whether you can use "distance or direction?" on writes you haven't seen.

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


QUIZ_EDGES = {
    "Q1": [0.2, 0.35, 0.5, 0.7],
    "Q2": [0.3, 0.6, 0.85, 1.2],
    "Q3": [-1.0, -0.5, -0.1, 0.5],
    "Q4": [0.3, 0.5, 0.7, 0.9],
    "Q5": [0.2, 0.4, 0.62, 0.9],
}

if MAIN:
    runs = {"Q1": float(integrated_edge_attribution_scores(make_planted_circuit(), ig_steps=1).max())}
    if RUN_GPT2:
        greater_than = next(iter(tasks))
        gt, world = results[greater_than], own_world[greater_than]
        everything_frozen = (ATTENTION, LAYERNORM)
        predicted, at_8 = world["predicted"], t.tensor([layer == 8 for layer, _ in gt_groups])
        layer_8 = ([s for (layer, _), s in gt_groups.items() if layer == 8], predicted[at_8], greater_than_metric)
        after_8, up_to_8 = (put_back(gpt2, transcoders, gt_graph, *layer_8, order) for order in [[9, 10, 11], range(1, 9)])
        runs["Q2"] = after_8[-1]
        print(f"Q2: {after_8[0]:.2f} with every transcoder, {after_8[-1]:.2f} with MLPs 9 to 11 back, {up_to_8[-1]:.2f} with MLPs 1 to 8 back")
        last_layer = gt_groups[(11, last_pos)]
        ln_frozen = real_effect(gpt2, transcoders, gt_graph, [last_layer], greater_than_metric, freeze=(LAYERNORM,))
        runs["Q3"] = ln_frozen.item()
        smaller = real_effect(gpt2, transcoders, gt_graph, list(gt_groups.values()), greater_than_metric, everything_frozen, 0.002).cpu() / 0.002
        runs["Q4"] = slope(predicted, smaller)
        half = {}
        with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, gt_graph)):
            for dose in [0.02, 0.5, 1.0]:
                effect = real_effect(gpt2, transcoders, gt_graph, [gt_groups[(0, last_pos)]], greater_than_metric, everything_frozen, dose)
                half[f"{dose:.0%}"] = effect.item() / dose / predicted_effect(gt_graph, gt_keep, gt_groups[(0, last_pos)])
        print("Q5:", {dose: round(x, 2) for dose, x in half.items()})
        runs["Q5"] = half["50%"]
        from_1, from_4 = (
            kept_by_entry(gt_graph, supernode_write(transcoders, gt_graph, gt_groups[(layer, year_pos)]), year_pos, greater_than_metric, range(9))
            for layer in [1, 4]
        )
        print("Q6, layer-1 write at layers 0 to 8:", [round(x, 2) for x in from_1])
        print("Q6, layer-4 write at layers 0 to 8:", [round(x, 2) for x in from_4])
        q6 = {"A": from_4[5], "B": from_4[0], "C": from_1[8], "D": from_1[4]}
        q6_ranking = Ranking.from_values(q6, eps=0.05)
        assert q6_ranking.key_text == quiz.questions["Q6"].key_text, f"Q6 key has drifted to {q6_ranking.key_text}"
    for question, value in runs.items():
        print(f"{question}: {value:+.3f} -> {letter(value, QUIZ_EDGES[question])}")
        assert letter(value, QUIZ_EDGES[question]) == quiz.questions[question].key, f"{question} key has drifted"
    print("The written key matches these runs.")
    if RUN_GPT2:
        fig = utils.plot_quiz_runs(runs, gt, world, smaller, [after_8[0], after_8[-1], up_to_8[-1]], half, q6)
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

From left to right. **Q2:** the slope of the layer-8 supernodes with every transcoder in place, with GPT-2's MLPs back
after layer 8, and with them back up to layer 8. **Q3:** the layer-11 supernode's effect with everything free, with
LayerNorm frozen, and in the graph; the last two are the same bar. **Q4:** GPT-2's effects per unit of dose at 0.2%
against those at 2%: they're the same. **Q5:** the share of the prediction that the replacement model delivers at
three doses. **Q6:** the four writes on `32`, with the layer each one enters at.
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

Extend it: add each supernode's top output tokens to the hover text (the decoder rows times `gpt2.W_U`, as in [6.2]),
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
## All the supernodes in four worlds

The two-by-two table for one supernode had a large interaction. Here is the same table for all of them: each world's
correlation with the graph, over all supernodes and without layer 0.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        print(f"{'r(predicted, measured)':<24}{'greater-than':^22}{'Tokyo':^22}")
        print(f"{'':<24}" + f"{'all':>8}{'no layer 0':>14}" * 2)
        for world, freeze in WORLDS.items():
            rs = []
            for name, (graph, keep, metric) in tasks.items():
                sets, predicted, above_0 = list(group_supernodes(graph, keep).values()), results[name]["predicted"], results[name]["above_0"]
                measured = real_effect(gpt2, transcoders, graph, sets, metric, freeze=freeze).cpu()
                rs += [float(pearson(predicted, measured)), float(pearson(predicted[above_0], measured[above_0]))]
            print(f"{world:<24}{rs[0]:>+8.2f}{rs[1]:>+14.2f}{rs[2]:>+8.2f}{rs[3]:>+14.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">r(predicted, measured)       greater-than             Tokyo         
                             all    no layer 0     all    no layer 0
both frozen                +0.49         +0.89   +0.90         +0.90
LayerNorm frozen           +0.81         +0.90   +0.42         +0.68
attention frozen           -0.04         +0.78   +0.75         +0.85
nothing frozen             +0.54         +0.77   +0.29         +0.70</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Without layer 0, freezing LayerNorm goes with a higher correlation on greater-than (0.77 to 0.90) and freezing
attention with a higher one on Tokyo (0.70 to 0.85). With both frozen, the graph gets 0.89 and 0.90.

Careful with the cells that *don't* change. On greater-than r is 0.77 with attention free and 0.78 with it frozen, but
that doesn't show that attention does nothing: a correlation can stay put while the effects behind it move. For `32`
alone, freezing attention took the effect from −0.35 to +0.55. And you know from Part 3 what these numbers rest on:
without layers 8 and 9 as well, the 0.77 is 0.33.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is the top path enough, and is all of it needed?

[8.4] scores a circuit in two ways. Its **faithfulness** is the fraction of the clean-minus-corrupt gap that it keeps
on its own. Its **minimality** is the smallest fraction of that gap you lose by removing one of its edges. An edge
that does nothing makes minimality 0.

Try both on Part 1's planted graph, where you know the answer. `top_attribution_path` is given: it searches for the
path with the largest product of absolute IG scores.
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
## The large-model version

[1.4.2] Part 4 builds the Dallas-to-Austin graph on Gemma 3 1B IT with the `circuit-tracer` library, groups its
features into hand-named supernodes, and steers them. Everything there is what you did here, with cross-layer
transcoders and a model large enough to do two-hop reasoning reliably. Take one of its supernodes and run this
lesson's test on it: predicted against measured in Gemma itself, with attention free and frozen, and a control at the
same site that pushes equally hard.

## What this lesson doesn't show

- **Supernodes by position and layer are a crude grouping.** [1.4.2] and Ameisen et al. group features by what they
  mean, by hand. Our rule is reproducible, but a group can mix features that push the metric in opposite directions, and
  removing it averages them out.
- **One kind of intervention.** We only zeroed features. Ameisen et al. also steer features up, and swap them between
  prompts; a graph can predict one kind of intervention well and another badly.
- **Per-layer transcoders, not cross-layer ones.** The released GPT-2 transcoders each replace one MLP. Cross-layer
  transcoders, as in `circuit-tracer`, let one feature write to every later layer, which shrinks the graph and changes
  the error nodes.
- **Two tasks and one model.** The greater-than prompts share one template, and so do the currency prompts, so this is
  two results and not eleven. Run a few of your own.
- **Whether GPT-2 goes through Japan.** The Tokyo graph has features on ` Tokyo`, but we never looked for one that means
  Japan, or swapped it for another country's. Ameisen et al. run that swap on a larger model. Here a direct
  association would fit the measurements just as well.
- **Why the transcoders respond differently.** The gap builds up over the MLPs. Our experiments don't say whether the
  transcoders miss features, or have the right features with the wrong slopes.
- **Why two ` euro` prompts break the pattern.** On Paris, GPT-2 answers with about a fifth of the promised effect
  wherever the write enters.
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
