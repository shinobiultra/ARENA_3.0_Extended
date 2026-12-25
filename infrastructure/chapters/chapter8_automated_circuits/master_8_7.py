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

Same graph, same arithmetic: one prediction is thirteen times too large, and one is about right. An attribution graph is a
linear stand-in, made by holding parts of the model still. Which of them is to blame? Is the graph's arithmetic wrong, is
the stand-in wrong about GPT-2, or does GPT-2 react in ways the graph left out? You'll test each of these on GPT-2 itself,
and by the end you'll be able to say where the factor of thirteen comes from.

**In this section you will:**

- check, on a planted graph, what an edge's score means and what it doesn't;
- build a transcoder attribution graph for GPT-2 with error nodes, prune it by influence, and read what it says;
- turn graph paths into quantitative predictions, and write the intervention on GPT-2 that could prove them wrong;
- build a control at the same site that pushes equally hard, and see how much of a 30-fold advantage is left;
- freeze what the graph holds fixed, on eleven prompts, and find out which supernodes decide the result;
- swap GPT-2's MLPs in and out of the graph's own model, one layer at a time;
- explore your graph in an interactive viewer.

**Prerequisites:** [1.4.2] SAE Circuits (Parts 2 to 4), [6.4] Transcoders and Attribution Graphs, [8.2] Attribution
Patching and EAP.

**Setup:** Part 1 runs on a CPU in seconds. Parts 2 and 3 need a CUDA GPU with about 8 GB free, plus a one-off download
of GPT-2 Small's twelve released transcoders (about 1.8 GB). After the download, the whole notebook runs in about
three minutes on a laptop GPU.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The planted graph

A seven-node graph we wrote by hand, with one planted path from `France` to a `Paris`-vs-`Rome` logit. You score its
edges two ways, exactly and with integrated gradients, and see how an attribution graph's edges differ from both.

> ##### Learning Objectives
>
> - Compute exact edge-ablation effects and edge-gate integrated gradients, and explain why their units differ
> - Say what an attribution graph's edge weight measures, and what it doesn't

### 2️⃣ A real graph

GPT-2 Small with released per-layer transcoders. You build the local replacement model (frozen attention and LayerNorm,
error nodes), compute every direct edge between features, prune the graph by influence, and group it into supernodes.

> ##### Learning Objectives
>
> - Explain what freezing attention and LayerNorm does to the model, and why error nodes are needed
> - Compute each node's total influence on the output, and prune the graph to 80% of it
> - Measure how much of the graph's influence sits on error nodes
> - Read a pruned graph as a story about the prompt, and say what evidence that story still lacks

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
> - Run one intervention in two models, and use the difference to locate an error
> - Split a wrong prediction into its causes, and say when it can't be split

### 🎯 Held-out Quiz

Six experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict how fewer integration steps, one swapped MLP, a frozen LayerNorm, a smaller step, a pruned graph and a finer
>   split by layer change a result you measured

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

Before we trust a graph built from a real model, we need a case where we know the answer. Here is one with seven nodes, in
topological order. Each node's value is its input plus the weighted sum of the nodes before it, so the graph is linear
and every path's contribution is the product of its edge weights.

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

Two ways to score an edge. You've met both in [8.2]; here they meet on a graph with a known answer.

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
- In a linear graph, an edge tells you exactly what its target loses when the source goes. The effect on the output is the
  sum over all the paths.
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
## What does the graph say?

Time to look at it. A supernode's write is a vector in the residual stream, so we can ask which tokens it pushes up,
just as [6.4] did for single features: multiply it by the unembedding. For the late supernodes on the last ` 17` we can do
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
below runs three controls on the supernodes that have one, from the loosest to the strictest. It adds a second prompt,
*"Fact: the currency used in the country whose capital is Tokyo is the"*. GPT-2's top answer is ` yen`, and the metric
is the logit of ` yen` minus ` dollar`.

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
        yen_metric = logit_diff_metric(" yen", " dollar")
        yen_tokens = gpt2.to_tokens("Fact: the currency used in the country whose capital is Tokyo is the")
        yen_graph = build_replacement_graph(gpt2, transcoders, yen_tokens, yen_metric)
        yen_keep = prune_graph(yen_graph, 0.8)
        tasks = {
            "greater-than (1732 -> 17__)": (gt_graph, gt_keep, greater_than_metric),
            "currency (Tokyo -> yen)": (yen_graph, yen_keep, yen_metric),
        }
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
  a supernode pushes 3.5 times as hard as its nearest control (median; largest 21.0) against 'random, same layer':
  30.3 times the average effect [16.1, 52.5], larger in 89% of pairs (Wilcoxon p = 4.1e-12) against 'same site,
  nearest activation':  6.4 times the average effect [3.7, 10.9], larger in 82% of pairs (Wilcoxon p = 2.9e-09)
  against 'same site, equal push':  1.5 times the average effect [0.9, 2.4], larger in 51% of pairs (Wilcoxon p =
  0.94) currency (Tokyo -&gt; yen): 94 supernodes have a control at their site a supernode pushes 2.8 times as hard as
  its nearest control (median; largest 46.5) against 'random, same layer': 17.2 times the average effect [10.3, 27.9],
  larger in 94% of pairs (Wilcoxon p = 2.7e-15) against 'same site, nearest activation':  6.8 times the average effect
  [4.7, 9.7], larger in 81% of pairs (Wilcoxon p = 6e-12) against 'same site, equal push':  2.1 times the average
  effect [1.4, 2.9], larger in 65% of pairs (Wilcoxon p = 0.0017)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Against random features from the layer, supernodes look 30 times stronger on greater-than and 17 times on Tokyo. Take
the nearest features at the same site instead, and that falls to 6 or 7 times. "Nearest" isn't near, though: the graph
took the strongest features. A supernode typically pushes 3.5 times as hard as its control on greater-than and 2.8
times on Tokyo, with extremes of 21 and 46.

So give the control a larger dose until it pushes equally hard. **On greater-than, nothing is left.** The supernode
beats its control in 51% of pairs, a coin flip. (The averages still differ by a factor of 1.5, because a few
supernodes are very strong, but the interval of 0.9 to 2.4 includes 1.) **On Tokyo a modest advantage survives:** 65%
of pairs, and twice the average effect. One caution: a control at 21 or 46 times its natural strength is far outside
anything GPT-2 produces, so this last comparison has a bias of its own.

Most of the headline number was the size of the push. That isn't worthless: finding the features that push hardest is part
of what influence is for. But "30 times more than random" doesn't show that the graph found the right *directions*, and on
greater-than we have no evidence that it did.

A few supernodes have no control, because the graph kept so much of their site that too few features were left, ` Tokyo`
at layer 0 among them. And nothing here says whether the graph's *numbers* are right. That's next.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What the graph held still

Now for the real test: does each supernode's prediction match what GPT-2 does? Every prediction was made with the
attention patterns frozen. The graph has edges for what a feature adds to the *values* that attention moves, and none
for where attention *looks*. If removing a feature sends a later head's attention somewhere else, that happens outside
the graph.

`real_effect` can take that away. Measure every supernode twice:

- **attention free**: GPT-2 as it is;
- **attention frozen**: every pattern held at its clean value, exactly as the graph assumes.

If attention's reactions are what the graph misses, freezing them should bring GPT-2 closer to its predictions.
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
year 17"* and six like the Tokyo one. Will freezing attention raise the correlation between predicted and measured
effects on both tasks, on neither, or on only one of them?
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
        "above_0": t.tensor([layer > 0 for layer, _ in groups]),  # which supernodes are not at layer 0
        "predicted": predict(True),
        "direct": predict(False),
        "free": real_effect(model, transcoders, graph, sets, metric_fn).cpu(),
        "frozen": real_effect(model, transcoders, graph, sets, metric_fn, freeze=(ATTENTION,)).cpu(),
    }


if MAIN:
    if RUN_GPT2:
        prompts = {}
        for noun, century, year in [("war", 17, 32), ("plan", 16, 45), ("siege", 18, 56), ("conflict", 17, 62), ("trip", 18, 34)]:
            text = f"The {noun} lasted from the year {century}{year} to the year {century}"
            prompts[f"{noun} {century}{year}"] = ("greater-than", text, lambda logits, yy=year: greater_than_metric(logits, yy))
        for city, coin in [("Tokyo", " yen"), ("London", " pound"), ("Moscow", " rub"), ("Beijing", " yuan"), ("Berlin", " euro"), ("Paris", " euro")]:
            text = f"Fact: the currency used in the country whose capital is {city} is the"
            prompts[city] = ("currency", text, logit_diff_metric(coin, " dollar"))
        tested = {}
        print(f"{'r(predicted, measured)':<28}{'free':>6}{'frozen':>8}   shift, 95% interval")
        for name, (task, text, metric) in prompts.items():
            graph = {"war 1732": gt_graph, "Tokyo": yen_graph}.get(name)
            graph = graph or build_replacement_graph(gpt2, transcoders, gpt2.to_tokens(text), metric)
            tested[name] = run_graph_test(gpt2, transcoders, graph, prune_graph(graph, 0.8), metric)
            r_free, r_frozen, (lo, hi) = agreement_shift(*(tested[name][k] for k in ["predicted", "free", "frozen"]))
            tested[name] |= {"task": task, "r_free": r_free, "r_frozen": r_frozen}
            print(f"{task:<14}{name:<14}{r_free:>+6.2f}{r_frozen:>+8.2f}   {r_frozen - r_free:+.2f} [{lo:+.2f}, {hi:+.2f}]")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">r(predicted, measured)        free  frozen   shift, 95% interval
greater-than  war 1732       +0.54   -0.04   -0.58 [-1.14, +0.02]
greater-than  plan 1645      +0.39   -0.01   -0.40 [-1.08, +0.35]
greater-than  siege 1856     +0.35   +0.26   -0.09 [-0.30, +0.09]
greater-than  conflict 1762  +0.40   -0.00   -0.41 [-0.71, +0.01]
greater-than  trip 1834      +0.21   +0.13   -0.08 [-0.41, +0.18]
currency      Tokyo          +0.29   +0.75   +0.46 [+0.09, +0.67]
currency      London         +0.05   +0.67   +0.62 [-0.59, +1.16]
currency      Moscow         +0.43   +0.91   +0.49 [+0.21, +0.72]
currency      Beijing        +0.42   +0.87   +0.45 [+0.20, +0.94]
currency      Berlin         +0.79   +0.59   -0.21 [-0.50, +0.14]
currency      Paris          +0.74   +0.71   -0.03 [-0.33, +0.17]</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The two tasks go opposite ways. On all five greater-than prompts, taking away attention's reactions makes GPT-2 follow
the graph *less*: the average correlation falls from 0.38 to 0.07. On four of the six currency prompts it follows the
graph more, by 0.45 to 0.62. The two prompts with the answer ` euro` start high and don't gain.

It's tempting to explain this straight away. "On greater-than, the graph was right for the wrong reason: attention's
reactions, which it knows nothing about, happened to push the same way." Two things should stop you.

- The five greater-than prompts are one sentence with other words and years filled in. That's one result seen five times,
  not five independent results.
- The intervals are wide. On 1732 the shift is −0.58, and its interval runs from −1.14 to +0.02. With 83 supernodes,
  that means a few of them carry the result. Before you explain a pattern, find out which points make it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which supernodes decide?

One correlation over 83 supernodes sounds like a verdict on the whole graph. Is it? An interval as wide as [−1.14, +0.02]
says that some supernodes count for far more than others. The quickest way to find them is to leave part of the graph out
and compute the correlation again.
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
        results = {"greater-than (1732 -> 17__)": tested["war 1732"], "currency (Tokyo -> yen)": tested["Tokyo"]}
        left_out = {}
        for name, res in results.items():
            pred, free, frozen, above_0 = (res[k] for k in ["predicted", "free", "frozen", "above_0"])
            left_out[name] = {kind: leave_one_layer_out(res["keys"], pred, res[kind]) for kind in ["free", "frozen"]}
            two_largest = pred.abs().topk(2).indices
            not_those_two = t.ones_like(above_0).index_fill(0, two_largest, False)
            print(f"\n{name:<44}{'free':>5}{'frozen':>8}   shift, 95% interval")
            for label, chosen in [("all", above_0 | True), ("without layer 0", above_0), ("without the two largest predictions", not_those_two)]:
                r_free, r_frozen, (lo, hi) = agreement_shift(pred[chosen], free[chosen], frozen[chosen])
                print(f"  {f'{label} ({int(chosen.sum())})':<42}{r_free:+.2f}   {r_frozen:+.2f}   {r_frozen - r_free:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            rank = lambda x: x.argsort().argsort().float()
            print(f"  {'rank correlation, all':<42}{pearson(rank(pred), rank(free)):+.2f}   {pearson(rank(pred), rank(frozen)):+.2f}")
            print(f"  {'direct edges only, without layer 0':<42}{pearson(res['direct'][above_0], free[above_0]):+.2f}   "
                  f"{pearson(res['direct'][above_0], frozen[above_0]):+.2f}")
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
  without the two largest predictions (81)  +0.75   +0.67   -0.08 [-0.33, +0.11]
  rank correlation, all                     +0.25   +0.10
  direct edges only, without layer 0        +0.48   +0.49
  layer 0 has 12 supernodes and 76% of the predictions' variance

currency (Tokyo -&gt; yen)                      free  frozen   shift, 95% interval
  all (108)                                 +0.29   +0.75   +0.46 [+0.09, +0.67]
  without layer 0 (94)                      +0.70   +0.85   +0.15 [+0.03, +0.40]
  without the two largest predictions (106) +0.44   +0.69   +0.24 [-0.02, +0.59]
  rank correlation, all                     +0.45   +0.58
  direct edges only, without layer 0        +0.68   +0.87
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
frozen. Leave out any other layer and you still see the reversal. It doesn't even take all of layer 0: drop only `32`
and the last ` 17`, and you get 0.75 and 0.67. **On Tokyo, a smaller rise is left**, from 0.70 to 0.85.

The bottom row shows how. A point's pull on Pearson's r grows with its distance from the mean, and layer 0 has 76% of
the variance of the greater-than predictions and 90% on Tokyo. The two labelled orange points lie so far out that they
tilt the whole line. Rank correlation gives every supernode the same weight, and on greater-than it moves much less,
from 0.25 to 0.10. (It's also a warning about the 0.77: most supernodes do very little, and the graph barely gets
*their* order right.)

So there was nothing to explain about attention and greater-than as such. A few layer-0 predictions are badly wrong, and
freezing attention moves those few effects a long way.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does that hold on the other nine prompts?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        for name, res in tested.items():
            pred, above_0 = res["predicted"], res["above_0"]
            res["r_free_above_0"], res["r_frozen_above_0"] = (float(pearson(pred[above_0], res[k][above_0])) for k in ["free", "frozen"])
            print(f"{res['task']:<14}{name:<14} all: {res['r_free']:+.2f} -> {res['r_frozen']:+.2f}    "
                  f"without layer 0: {res['r_free_above_0']:+.2f} -> {res['r_frozen_above_0']:+.2f}")
        fig = utils.plot_prompt_shifts(tested, without_layer_0=True)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_prompts_without_layer_0.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greater-than  war 1732       all: +0.54 -&gt; -0.04    without layer 0: +0.77 -&gt; +0.78
greater-than  plan 1645      all: +0.39 -&gt; -0.01    without layer 0: +0.91 -&gt; +0.91
greater-than  siege 1856     all: +0.35 -&gt; +0.26    without layer 0: +0.88 -&gt; +0.86
greater-than  conflict 1762  all: +0.40 -&gt; -0.00    without layer 0: +0.84 -&gt; +0.84
greater-than  trip 1834      all: +0.21 -&gt; +0.13    without layer 0: +0.86 -&gt; +0.85
currency      Tokyo          all: +0.29 -&gt; +0.75    without layer 0: +0.70 -&gt; +0.85
currency      London         all: +0.05 -&gt; +0.67    without layer 0: +0.50 -&gt; +0.70
currency      Moscow         all: +0.43 -&gt; +0.91    without layer 0: -0.02 -&gt; +0.60
currency      Beijing        all: +0.42 -&gt; +0.87    without layer 0: +0.81 -&gt; +0.92
currency      Berlin         all: +0.79 -&gt; +0.59    without layer 0: +0.66 -&gt; +0.62
currency      Paris          all: +0.74 -&gt; +0.71    without layer 0: +0.66 -&gt; +0.62</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**On greater-than, yes.** Without layer 0, freezing attention moves none of the five correlations by more than 0.02,
and all of them are higher than before, at 0.77 to 0.91.

**On the currency prompts, a smaller effect of attention is left.** Tokyo, London and Beijing still gain 0.11 to 0.20.
Moscow gains more than before: without layer 0, its graph gets nothing right until attention is frozen. The two ` euro`
prompts still don't gain. So on some prompts the graph really does miss where attention looks, and on greater-than
it was never about attention.

Leaving points out is a diagnosis, not a repair. The graph does make predictions about layer 0, they're its largest,
and they are wrong. Why?

From here on, we'll print each correlation with and without layer 0.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The graph's own world

What's wrong with the layer-0 predictions? There are two places to look: the graph could be wrong about the model it was
built from, or that model could be wrong about GPT-2.

So run the *same* intervention, your `real_effect`, in both models, with everything the graph froze held still:
attention and LayerNorm. Now only one difference is left. GPT-2 has its own MLPs, and the replacement model has
transcoders plus fixed errors. On the untouched prompt the two give the same output.

`replacement_hooks` swaps the MLPs in, and `model.hooks` keeps them swapped while your function runs. The graph is a
linear approximation, so take small steps: a dose of 2%. Divide each effect by its dose to compare it with full
removal. Use the unpruned graph, so that pruning can't be to blame.

**Make a prediction first:** sketch the plot of measured against predicted effect. Where do the replacement model's points
fall? Where do GPT-2's fall, for layer 0 and for the later layers?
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
        print(f"{'everything frozen, effect / dose':<34}{'slope: all':>12}{'layers 1-11':>13}{'layer 0':>9}{'r: all':>10}{'layers 1-11':>13}{'largest miss':>14}")
        for name, (graph, keep, metric) in tasks.items():
            groups, above_0 = group_supernodes(graph, keep), results[name]["above_0"]
            sets, everything = list(groups.values()), t.arange(graph.n_feat, device=device)
            predicted = t.tensor([predicted_effect(graph, everything, s) for s in sets])
            per_unit = lambda dose: real_effect(gpt2, transcoders, graph, sets, metric, (ATTENTION, LAYERNORM), dose).cpu() / dose
            with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, graph)):
                runs = {"replacement model, dose 2%": per_unit(0.02), "replacement model, dose 0.2%": per_unit(0.002)}
            runs["GPT-2, dose 2%"] = per_unit(0.02)
            own_world[name] = {"predicted": predicted, "above_0": above_0} | runs
            print(name)
            for label, measured in runs.items():
                slopes = [slope(predicted[m], measured[m]) for m in [above_0 | True, above_0, ~above_0]]
                rs = [float(pearson(predicted[m], measured[m])) for m in [above_0 | True, above_0]]
                miss = float((measured - predicted).abs().max())
                print(f"  {label:<32}{slopes[0]:>12.2f}{slopes[1]:>13.2f}{slopes[2]:>9.2f}{rs[0]:>10.2f}{rs[1]:>13.2f}{miss:>14.2f}")
        fig = utils.plot_own_world(own_world)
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
**What do you notice?** Compare the orange points with the grey squares above and below them. What does the graph promise
for layer 0, what does its own model do, and what does GPT-2 do?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">everything frozen, effect / dose    slope: all  layers 1-11  layer 0    r: all  layers 1-11  largest miss
greater-than (1732 -&gt; 17__)
  replacement model, dose 2%              1.00         1.00     1.00      1.00         1.00          0.60
  replacement model, dose 0.2%            1.00         1.00     1.00      1.00         1.00          0.15
  GPT-2, dose 2%                          0.21         0.96     0.05      0.40         0.88          4.62
currency (Tokyo -&gt; yen)
  replacement model, dose 2%              0.97         0.99     0.97      1.00         1.00          0.27
  replacement model, dose 0.2%            1.00         1.00     1.00      1.00         1.00          0.10
  GPT-2, dose 2%                          0.16         0.63     0.12      0.52         0.83          6.80</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**The graph is right about its own world.** The replacement model sits on the diagonal, at layer 0 too: slope 1.00 on
greater-than and 0.97 on Tokyo. How closely depends on the step. The largest miss on greater-than is 0.60 at a 2%
dose, and 0.15 with steps ten times smaller. With attention, LayerNorm and errors fixed, the ReLUs are the only
nonlinear part left. Every ReLU that switches on or off during the step adds an error, and a smaller step switches
fewer.

**GPT-2 hardly reacts to layer 0 at all.** The graph promises changes of 5 and more, its own model delivers them, and
GPT-2 stays far behind: a slope of 0.05 on greater-than and 0.12 on Tokyo. The later layers' supernodes with large
predictions do follow the graph, with slopes of 0.96 and 0.63. (Slope and r are decided by the large predictions, so
this says little about the crowd near zero.)

Nothing about attention or LayerNorm can explain this, because both are frozen in both models. The vector we subtract
is the same too. Only the MLPs that respond to it differ. A transcoder is trained to match what an MLP *outputs*.
Nothing trains it to match how that output *changes* when the input moves, and the error node can't help: it is a
constant, so it's right on this prompt and silent about any other. Two functions can meet at a point and have
different slopes there, and a graph is made of slopes.

It's also why you wrote `real_effect` on GPT-2. Validate a graph in its own replacement model, and you'd report a
near-perfect score.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why layer 0?

GPT-2's MLPs answer a change differently from their transcoders. But why does that ruin the predictions for layer 0,
and not those for the large supernodes of layers 8 and 9?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which explanation is right?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

No code this time. Write down **two** explanations that would both produce the figure above. Then find an experiment
for which they predict different results, using only functions you already have (look at the arguments of
`replacement_hooks`), and sketch the curve that each one predicts.

<details>
<summary>Hint</summary>

A path from layer 0 to the output can pass through eleven stand-in MLPs, and a path from layer 9 through two. Is it the
number of stand-ins that matters, or one in particular?
</details>

<details>
<summary>Answer - one good pair</summary>

- **It adds up.** Every transcoder answers a change a little differently from its MLP, and a path from layer 0 meets
  all of them.
- **One bad stand-in.** A single transcoder is badly wrong about changes, and most layer-0 paths go through it.

Go from one model to the other one MLP at a time, and follow the slope of the layer-0 supernodes. If the errors add
up, it falls a little with every swap. If one transcoder is to blame, it stays near 1 until that layer is swapped, and
then drops.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is one such experiment. Start from the replacement model, with everything frozen, and put GPT-2's own MLPs back:
first layer 1, then layers 1 and 2, and so on up to layer 11. After each swap, measure the layer-0 supernodes and take
their slope against the graph's predictions.

**Make a prediction first:** the slope starts at 1.00 and has to end at 0.05. Draw the line in between that you
expect.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_GPT2:
        put_back = {}
        for name, (graph, keep, metric) in tasks.items():
            above_0, predicted = own_world[name]["above_0"], own_world[name]["predicted"]
            layer_0 = [s for (layer, _), s in group_supernodes(graph, keep).items() if layer == 0]
            put_back[name] = []
            for last_real in range(graph.n_layers):  # GPT-2's MLPs at layers 1 to last_real, transcoders after that
                stand_ins = range(last_real + 1, graph.n_layers)
                with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, graph, stand_ins)):
                    measured = real_effect(gpt2, transcoders, graph, layer_0, metric, (ATTENTION, LAYERNORM), 0.02).cpu() / 0.02
                put_back[name].append(slope(predicted[~above_0], measured))
        print("GPT-2's own MLPs at layers 1 to  " + "".join(f"{k if k else 'none':>6}" for k in range(12)))
        for name, slopes in put_back.items():
            print(f"{name:<33}" + "".join(f"{x:>6.2f}" for x in slopes))
        fig = utils.plot_put_back(put_back)
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attribution_graphs_put_back.png" width="620">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">GPT-2's own MLPs at layers 1 to    none     1     2     3     4     5     6     7     8     9    10    11
greater-than (1732 -&gt; 17__)        1.00  0.86  0.60  0.41  0.29  0.14  0.10  0.08  0.08  0.06  0.04  0.05
currency (Tokyo -&gt; yen)            0.97  1.09  0.79  0.64  0.52  0.45  0.36  0.30  0.27  0.22  0.20  0.12</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**It adds up.** On greater-than, each of the first five swaps takes a bite out of the slope: 0.86, 0.60, 0.41, 0.29,
0.14. On Tokyo the decline is slower and runs all the way to layer 11. (The very first swap even makes the effect a
little larger there, so not every transcoder errs in the same direction.) No single swap takes away most of the
effect.

So "layer 0" was a symptom. What sets those supernodes apart is how many MLPs lie between them and the output. That
says something about the layers above it, too, and we haven't checked it yet.

One caution: the losses depend on what has been swapped already, so another order would give another curve. Don't read one
layer's share of the blame off this one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One supernode, seven answers

The introduction left you with a prediction thirteen times too large: the graph says that removing `32` at layer 0
costs the metric 4.64, and GPT-2 says 0.35. You now have every tool to split that factor. Take the assumptions back
one at a time:

1. the graph's linear prediction, and the same prediction with the `floor`;
2. the replacement model itself, with attention and LayerNorm frozen, at full removal;
3. GPT-2 with both frozen, with only one of them frozen, and with nothing frozen.

Do the same for the last ` 17` at layer 0.

**Make a prediction first:** which step will close most of the gap for `32`: the floor, GPT-2's own MLPs, or letting
attention and LayerNorm react?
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

**For `32`, the factor of thirteen splits cleanly:** about 2 × 3.7 × 1.8.

- **The floor takes a factor of 2.** To get −4.64, the graph has to push features below zero, which no ReLU allows.
  With the floor, its prediction is −2.32, and the replacement model gives −2.31. So half of the predicted effect was
  wrong *in the graph's own world*, before GPT-2 came into it. The graph is right about small steps, and removing a
  supernode isn't one.
- **GPT-2's own MLPs take a factor of 3.7**, from −2.31 to −0.63. That's the gap you just measured.
- **Letting attention and LayerNorm react takes a factor of 1.8**, from −0.63 to −0.35.

**For the last ` 17`, it doesn't split at all.** With both frozen, the effect is +0.03. Let only attention react, and
it's −4.05. Let only LayerNorm react, and it's +2.19. Added up, that would make −1.89 with nothing frozen, and GPT-2
gives −0.72. The missing +1.17 is an *interaction*: how LayerNorm reacts depends on what attention did. It's larger
than the −0.72 we set out to explain. That limits what you can say.

- **You can't split −0.72 into "attention's part" and "LayerNorm's part".** What each one adds depends on whether the
  other is free. Freezing one thing at a time gives you one of several answers.
- **+0.03 doesn't mean the features do nothing.** An effect on the metric is a sum over many routes, and large pushes in
  opposite directions can cancel. To tell "no effect" from "cancelled", you'd have to block the routes one by one.
- **The right sign isn't confirmation.** The graph's −2.73 and GPT-2's −0.72 agree on the direction, and hold nothing else
  in common.

The same goes for the neat split of `32`: take the steps in another order, and the factors change.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What about all the other supernodes? Here is each world's correlation with the graph, with and without layer 0.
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

Without layer 0, each prompt has one assumption that matters. On greater-than it's LayerNorm: freezing it takes the
correlation from 0.77 to 0.90, and freezing attention does nothing. On Tokyo it's attention: 0.70 to 0.85, and
LayerNorm does nothing. With both frozen, the graph gets 0.89 and 0.90. That's the result the first figure hid behind
a few points.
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

This is the indirect object identification (IOI) task from [1.4.1], and here layer 0 *isn't* the story. With or without
it, the graph's predictions are useless until attention is frozen: the shift is +0.78 with layer 0 and +0.79 without. That
fits what you know about the task. GPT-2 solves it with heads that look for the repeated name and copy the other one.
Remove the features of a name, and those heads look somewhere else, which this graph has no edge for.

Layer 0 is wrong in its usual way too: the graph says −5.63 for ` Mary`, and GPT-2 says −0.13, or −0.86 with attention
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
- **One correlation can be a verdict on two points.** Freezing attention seemed to ruin the greater-than predictions.
  Without twelve layer-0 supernodes, it did nothing. Leave parts out before you explain a pattern.
- **A graph can be right about its own model and wrong about GPT-2.** GPT-2 hardly reacts to the layer-0 supernodes, which
  had the largest predictions, and its own MLPs are the reason. The gap builds up over the MLPs on the way to the output,
  with no single one to blame.
- **A prediction can fail in four places:** where a ReLU can't go below zero, where a transcoder responds differently
  from its MLP, where attention looks, and how LayerNorm rescales. For `32` the factor of thirteen splits into these.
  For the last ` 17` it doesn't, because attention and LayerNorm interact.
- **"30 times more than random" can be all push.** Against a control at the same site that pushes equally hard,
  greater-than's supernodes had no advantage, and Tokyo's had a modest one.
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

Questions 2 to 6 use GPT-2, so they need the GPU run; on a CPU, answer them anyway and skip their reveals.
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

## Q2. One MLP back &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** On greater-than, with everything frozen and a 2% dose, the layer-0 supernodes had a slope of 1.00
with transcoders at every layer. Then you put GPT-2's own MLPs back at layers 1 to 5, one after the other.

**This question changes.** You put back only one of them, layer 5. Every other layer keeps its transcoder.

```diff
- replacement_hooks(gpt2, transcoders, gt_graph, range(6, 12))
+ replacement_hooks(gpt2, transcoders, gt_graph, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11])
```

The slope of the layer-0 supernodes is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.3 | 0.3 to 0.55 | 0.55 to 0.85 | 0.85 or more |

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

## Q6. Four groups of layers &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 6 points

**From the lesson.** With everything frozen and a 2% dose, GPT-2 hardly reacted to greater-than's layer-0 supernodes,
while the supernodes of layers 1 to 11 had a slope of 0.96.

**This question changes.** You split those later layers up. For each group of supernodes, take the average distance
between GPT-2's effect and the graph's prediction, and divide it by the average size of the predictions: 0 is a
perfect graph, and 1 is as bad as predicting no effect at all. The groups are **A** layer 0, **B** layers 1 to 4,
**C** layers 5 to 8, **D** layers 9 to 11.

```diff
- slope(predicted[above_0], measured[above_0])
+ (measured[group] - predicted[group]).abs().mean() / predicted[group].abs().mean()
```

Order A, B, C and D by this error, smallest first, with `=` for two within 0.05 of each other. Write it like
`A < B < C = D`.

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
    "Q6": "",  # e.g. "A < B < C = D": smallest error first, = for a tie within 0.05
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
        "Q2": Interval("d", points=3),
        "Q3": Interval("c", points=3),
        "Q4": Interval("a", points=3),
        "Q5": Interval("e", points=3),
        "Q6": Ranking("D < C < A = B"),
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
<summary>Reveal - Q2: one MLP back</summary>

**Answer: d (0.69).** One real MLP takes away about a third of the effect, and the other ten transcoders keep the rest
close to what the graph predicts. In the lesson, putting back layer 5 after layers 1 to 4 halved the slope, from 0.29
to 0.14. Starting from 1.00, the same swap takes a smaller but still visible bite. If you chose a or b, you expected
one guilty layer. If you chose e, you took "it adds up" to mean that no single layer matters.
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
<summary>Reveal - Q5: the pruned graph</summary>

**Answer: e (0.98).** Dropping 6565 of the 7104 features hardly changes the predictions. It isn't down to a few points
this time: without layer 0 the correlation is 1.00, and on Tokyo it's 0.90 with layer 0 and 0.95 without. The features
that were pruned are many, but few of the strong paths out of a kept supernode need them. That also tells you what
*isn't* wrong with this graph: in GPT-2 the full graph fails as well, so pruning isn't the reason. If you chose c or
d, you may have read "80% of the influence" as "80% of the accuracy". If you chose a or b, you expected the dropped
features to matter together even though none of them matters alone. That can happen, and it's why you'd run this
check.
</details>

<details>
<summary>Reveal - Q6: four groups of layers</summary>

**Answer: D < C < A = B** (0.17, 0.59, 1.03 and 1.04). **Layer 0 isn't special.** The graph is just as wrong about
layers 1 to 4, relative to what it predicts there. You didn't see it in the figure because those predictions are
small, and a slope over layers 1 to 11 is decided by the large predictions from layers 8 and 9. What counts is the
number of MLPs between a supernode and the output, which is what the swapping experiment suggested. Layer 0 stood out
because it combines the longest paths with the largest predictions. Tokyo gives the same order: 0.12, 0.63, 0.92 and
0.90. If you put A last on its own, you took "layer 0" for the explanation, and not the distance.
</details>

## What this quiz tested

- **Q1** checks that you know what the IG integral averages over, and why one step isn't enough for a deep path.
- **Q2** asks whether you can turn "it adds up" into a number for one layer.
- **Q3** asks which of the graph's assumptions can matter at a given place in the model.
- **Q4** asks which of the graph's errors a smaller step can remove.
- **Q5** asks whether pruning is one of the reasons the predictions fail.
- **Q6** asks whether you know why layer 0 failed, or only that it did.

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
    "Q2": [0.1, 0.3, 0.55, 0.85],
    "Q3": [-1.0, -0.5, -0.1, 0.5],
    "Q4": [0.3, 0.5, 0.7, 0.9],
    "Q5": [0.5, 0.7, 0.8, 0.9],
}

if MAIN:
    runs = {"Q1": float(integrated_edge_attribution_scores(make_planted_circuit(), ig_steps=1).max())}
    if RUN_GPT2:
        greater_than = next(iter(tasks))
        gt, world = results[greater_than], own_world[greater_than]
        predicted, above_0 = world["predicted"], world["above_0"]
        args = (gpt2, transcoders, gt_graph, list(gt_groups.values()), greater_than_metric, (ATTENTION, LAYERNORM))
        with gpt2.hooks(fwd_hooks=replacement_hooks(gpt2, transcoders, gt_graph, [k for k in range(12) if k != 5])):
            one_back = real_effect(*args, 0.02).cpu() / 0.02
        runs["Q2"] = slope(predicted[~above_0], one_back[~above_0])
        last_layer = gt_groups[(11, last_pos)]
        ln_frozen = real_effect(gpt2, transcoders, gt_graph, [last_layer], greater_than_metric, freeze=(LAYERNORM,))
        runs["Q3"] = ln_frozen.item()
        smaller = real_effect(*args, 0.002).cpu() / 0.002
        runs["Q4"] = slope(predicted, smaller)
        for name in tasks:
            pruned, stand_in = results[name]["predicted"], own_world[name]["replacement model, dose 2%"]
            m = own_world[name]["above_0"]
            print(f"Q5, {name}: r {pearson(pruned, stand_in):.2f}, without layer 0 {pearson(pruned[m], stand_in[m]):.2f}")
        runs["Q5"] = float(pearson(gt["predicted"], world["replacement model, dose 2%"]))
        q6 = {}
        for name in tasks:
            groups = {"A": range(1), "B": range(1, 5), "C": range(5, 9), "D": range(9, 12)}
            pred, measured = own_world[name]["predicted"], own_world[name]["GPT-2, dose 2%"]
            layers = t.tensor([layer for layer, _ in results[name]["keys"]])
            for group, members in groups.items():
                m = t.isin(layers, t.tensor(list(members)))
                groups[group] = float((measured[m] - pred[m]).abs().mean() / pred[m].abs().mean())
            q6[name] = groups
            print(f"Q6, {name}:", {k: round(v, 2) for k, v in groups.items()})
        q6_ranking = Ranking.from_values(q6[greater_than], eps=0.05)
        assert q6_ranking.key_text == quiz.questions["Q6"].key_text, f"Q6 key has drifted to {q6_ranking.key_text}"
    for question, value in runs.items():
        print(f"{question}: {value:+.3f} -> {letter(value, QUIZ_EDGES[question])}")
        assert letter(value, QUIZ_EDGES[question]) == quiz.questions[question].key, f"{question} key has drifted"
    print("The written key matches these runs.")
    if RUN_GPT2:
        fig = utils.plot_quiz_runs(runs, gt, world, smaller, q6)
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

From left to right. **Q2:** the slope of the layer-0 supernodes with every transcoder in place, with layer 5's MLP
back, and with all of GPT-2's MLPs. **Q3:** the layer-11 supernode's effect with everything free, with LayerNorm
frozen, and in the graph; the last two are the same bar. **Q4:** GPT-2's effects per unit of dose at 0.2% against
those at 2%: they're the same. **Q5:** the pruned graph's predictions against the replacement model. **Q6:** the
graph's relative error in GPT-2 by group of layers, on both prompts.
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
  two results and not eleven. Why the two ` euro` prompts differ from the other four, we don't know. Run a few of your
  own.
- **Whether GPT-2 goes through Japan.** The Tokyo graph has features on ` Tokyo`, but we never looked for one that means
  Japan, or swapped it for another country's. Ameisen et al. run that swap on a larger model. Here a direct
  association would fit the measurements just as well.
- **Why the transcoders respond differently.** The swapping experiment says the gap builds up over the MLPs. It
  doesn't say whether the transcoders miss features, or have the right features with the wrong slopes, and it can't
  separate the layers cleanly, because the order of the swaps matters too.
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
