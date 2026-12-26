# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[{'title': 'The planted circuit', 'icon': '1-circle-fill', 'subtitle': ''}, {'title': 'Feature circuits on GPT-2', 'icon': '2-circle-fill', 'subtitle': ''}, {'title': 'SHIFT', 'icon': '3-circle-fill', 'subtitle': ''}, {'title': 'Held-out Quiz', 'icon': 'bullseye', 'subtitle': ''}, {'title': 'Bonus', 'icon': 'star', 'subtitle': ''}]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [8.6] Sparse Feature Circuits and SHIFT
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
"The keys to the cabinet" is followed by " are", not " is". GPT-2 gets this right even though the nearest noun,
"cabinet", is singular. Which of its sparse autoencoder (SAE) features carry "plural subject" from the word "keys"
across "to the cabinet" to the verb?

In this lesson you'll find out. You will build a graph of SAE features and error nodes, one layer at a time, that
accounts for the model's plural-over-singular preference. A graph of 1,000 feature nodes, together with the
error nodes, recovers 75% of the behaviour on held-out prompts, while random graphs of the same size recover
54%. Then you'll use the same machinery to remove a bias from a classifier by deleting the features a
human picked, and see how much a person's judgement adds over a ranking alone.

This is the method of Marks et al., *Sparse Feature Circuits* (2024), with two changes. We use GPT-2 Small and the
released residual-stream SAEs from Chapter 6 instead of Pythia-70M and its dictionaries, and our nodes are the
features and error terms of the residual stream, not of attention and MLP outputs.

**In this section you will:**

- patch edges exactly on a planted circuit, and see attribution patching (EAP) fail where integrated gradients (IG)
  don't;
- attribute GPT-2's agreement behaviour to SAE features and error nodes, layer by layer;
- score the skip-connection edges between features of adjacent layers;
- threshold a feature graph and test its faithfulness against random graphs of the same size;
- remove a spurious feature from a classifier by judging features yourself (SHIFT), and measure what it fixes.

**Prerequisites:** [6.1] SAE Variants and [8.2] Attribution Patching and EAP.

The upstream lesson [1.4.2] SAE Circuits builds the same kind of graph with its own code, and is worth doing first.

**Setup:** about 2 minutes on a CUDA GPU with 12 GB (117 s and 9.1 GB peak on an RTX 5090 Laptop); Part 1 runs on a CPU
in a second. It downloads about 2 GB: GPT-2 Small, the 12 residual SAEs (1.7 GB) and a Bias in Bios slice (96 MB).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The planted circuit

Six source features, four receivers and a nonlinear readout, small enough to check every number by hand.

> ##### Learning Objectives
>
> - Compute the exact effect of patching one edge, and compare it with a gradient estimate
> - See why one gradient step fails on a saturated readout and why integrated gradients recovers the effect

### 2️⃣ Feature circuits on GPT-2

GPT-2 Small, the released `gpt2-small-res-jb` SAEs on every layer, and subject-verb agreement across a prepositional
phrase.

> ##### Learning Objectives
>
> - Split every layer's residual stream into SAE features plus an error node that sum back to it
> - Attribute the plural-versus-singular preference to those nodes with integrated gradients, and check it against
>   exact patching
> - Score the skip-connection edges from one layer's features to the next
> - Threshold the scores into a graph, run the model on just that graph, and compare with random graphs of the same size

### 3️⃣ SHIFT

Bias in Bios: a profession classifier that has learned gender.

> ##### Learning Objectives
>
> - Train a probe on a gender-confounded training set and measure its worst-group accuracy
> - Attribute the probe to SAE features, read the top ones and choose the ones about gender yourself
> - Ablate them, retrain, and compare with random features and with unread top-ranked features
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display

chapter = "chapter8_automated_circuits"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / "part6_sparse_feature_circuits"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part6_sparse_feature_circuits.tests as tests
import part6_sparse_feature_circuits.utils as utils

MAIN = __name__ == "__main__"
device = "cuda" if t.cuda.is_available() else "cpu"
t.manual_seed(0)
print(f"torch={t.__version__} | device={device}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The planted circuit
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A feature circuit says which features, and which connections between them, produce a behaviour. Before using one on
GPT-2 we want a case where the answer is known.

Here six **source** features (`utils.TOY_CLEAN` and `utils.TOY_CORRUPT` are their values on a clean and a corrupt
prompt) feed four **receiver** features through a weight matrix `utils.TOY_EDGES`. Receiver $j$ takes the value
$r_j = \sum_i s_i W_{ij}$, and the metric is a nonlinear readout of the receivers,
$m = \sum_j v_j \tanh(\kappa r_j)$, where $\kappa$ sets how quickly the readout saturates.

Only two edges are planted: source 0 to receiver 0 and source 1 to receiver 1. Source 0 is on in the clean run and
off in the corrupt one, and source 1 the other way round. Source 4 sends a little to receiver 0 in both runs. The
rest are nuisance edges that don't change between the runs.

The **effect of an edge** is how much the metric drops when that one edge's contribution (its weight times the change
in its source) is patched from clean to corrupt in the clean run. That is the ground truth. Attribution patching
estimates it with gradients instead of $24$ separate patches.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `exact_edge_patch_scores`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return a `(sources, receivers)` tensor whose $(i, j)$ entry is `metric(clean receivers) - metric(patched receivers)`,
where the patched receivers differ from the clean ones only in receiver $j$, which loses
$W_{ij} (s_i^{\text{clean}} - s_i^{\text{corrupt}})$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def exact_edge_patch_scores(clean_src: t.Tensor, corrupt_src: t.Tensor, edges: t.Tensor, metric) -> t.Tensor:
    """Exact effect of patching each source -> receiver edge. `metric` maps the receivers to a number."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    receivers = clean_src @ edges
    base = metric(receivers)
    scores = t.zeros_like(edges)
    for i in range(edges.shape[0]):
        for j in range(edges.shape[1]):
            patched = receivers.clone()
            patched[j] -= edges[i, j] * (clean_src[i] - corrupt_src[i])
            scores[i, j] = base - metric(patched)
    return scores
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_exact_edge_patch_scores(exact_edge_patch_scores)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Loop over every edge. Clone the clean receivers, subtract that one edge's change from one entry, and take the
difference of the metric.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `edge_scores_ig`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

An edge's gradient estimate is its weight times the change in its source times the gradient of the metric with
respect to its receiver. **EAP** takes that gradient once, at the clean point. **Integrated gradients (IG)** averages
the gradient over `steps` points on the straight line from the corrupt receivers to the clean ones, at
$\alpha = 1/\text{steps}, 2/\text{steps}, \dots, 1$. With one step, IG is EAP.

Return the `(sources, receivers)` scores.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def edge_scores_ig(clean_src: t.Tensor, corrupt_src: t.Tensor, edges: t.Tensor, metric, steps: int = 1) -> t.Tensor:
    """Gradient estimate of every edge's effect, averaged over `steps` points from corrupt to clean."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    r_clean, r_corrupt = clean_src @ edges, corrupt_src @ edges
    grad_sum = t.zeros_like(r_clean)
    for k in range(1, steps + 1):
        point = (r_corrupt + k / steps * (r_clean - r_corrupt)).requires_grad_(True)
        metric(point).backward()
        grad_sum += point.grad
    grad = grad_sum / steps
    return (clean_src - corrupt_src)[:, None] * edges * grad[None, :]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_edge_scores_ig(edge_scores_ig)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For each of the `steps` points, make the receiver vector a leaf with `requires_grad_(True)`, call `metric(point).backward()`
and add `point.grad`. The gradient depends only on the receiver, so the edge score is that average gradient times
`(clean_src - corrupt_src)[:, None] * edges`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the readout has $\kappa = 3$, so receiver 0 at its clean value $2.3$ is deep in the flat
part of $\tanh$. Will one gradient step (EAP) or 1000 integrated-gradient steps get the two planted edges right? In which
direction will the worse one be wrong?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

KAPPA = 3.0
if MAIN:

    def toy_readout(receivers, scale=KAPPA):
        return utils.toy_metric(receivers, scale)

    exact = exact_edge_patch_scores(utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, toy_readout)
    eap = edge_scores_ig(utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, toy_readout, steps=1)
    ig = edge_scores_ig(utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, toy_readout, steps=1000)
    planted = {"0 -> 0": (0, 0), "1 -> 1": (1, 1), "4 -> 0": (4, 0)}
    table = pd.DataFrame(
        {
            name: {"exact": exact[ij].item(), "EAP": eap[ij].item(), "IG (1000 steps)": ig[ij].item()}
            for name, ij in planted.items()
        }
    ).T
    display(table.round(4))
    print(f"largest error over all 24 edges: EAP {(eap - exact).abs().max():.4f}, IG {(ig - exact).abs().max():.2e}")

    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    ax.plot([-1, 1], [-1, 1], color="gray", lw=1, label="exact")
    ax.scatter(exact.flatten(), eap.flatten(), s=60, color="#c8553d", label="EAP (1 step)")
    ax.scatter(exact.flatten(), ig.flatten(), s=22, color="#2a6f97", label="IG (1000 steps)")
    ax.set(xlabel="exact patching effect", ylabel="estimate", title="Edge effects on the planted circuit")
    ax.legend(frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_edges.png" width="500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The planted edges 0 to 0 and 1 to 1 have exact effects 0.28 and 1.00. EAP gets them wrong in
opposite directions. For edge 0 to 0 the clean receiver sits on the flat part of the $\tanh$, where the gradient is
nearly 0, so EAP says 0.0. For edge 1 to 1 the clean receiver is at 0, where the $\tanh$ is steepest, so
the linear estimate overshoots to 6.0 (largest error over all edges: 5.0). IG averages the gradient along the
path from corrupt to clean and gets within 0.003 of the exact patch everywhere. This is a first-order method
failing on a nonlinearity, not a bug.

Every nuisance edge scores 0 in all three rows, so the planted graph is exactly the two edges.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Feature circuits on GPT-2
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The task.** Each prompt is a clean/corrupt pair of the same length:

| | clean | corrupt |
|---|---|---|
| prompt | The keys to the cabinet | The key to the cabinet |
| next token | ` are` | ` is` |

The metric is $m = \text{logit}(\text{" are"}) - \text{logit}(\text{" is"})$ at the last position. A **circuit** is a
set of nodes that, when everything else is replaced by the corrupt run, still gives the clean metric.

**The nodes.** The released `gpt2-small-res-jb` SAEs read the residual stream before each of the 12 blocks
(`blocks.{l}.hook_resid_pre`). At every layer $l$ and token position, the residual is split exactly as

$$x = W_{dec}^\top f(x) + b_{dec} + \varepsilon,\qquad \varepsilon = x - \operatorname{dec}(f(x)),$$

so the nodes are the 24,576 **features** $f_i$ and one **error node** $\varepsilon$ (the part of the residual the SAE
doesn't explain). Leaving the error out would hide whatever the SAE misses.

**The scores.** Replacing a node's value by its corrupt-run value changes $m$ by roughly
(change in the node) $\times$ (gradient of $m$ with respect to the node). A feature moves the residual along its
decoder row, so its gradient is $\nabla_x m \cdot W_{dec,i}$, and the error node's is $\nabla_x m$ itself. We average
the gradient over $10$ points on the path from the corrupt embeddings to the clean ones, as in Part 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    model = utils.load_gpt2(device)
    saes = utils.load_saes(device)
    clean_tokens, corrupt_tokens, are_id, is_id = utils.agreement_prompts(model, "prep", n=300)
    clean_tokens, corrupt_tokens = clean_tokens.to(device), corrupt_tokens.to(device)
    N_DISCOVER = 150
    discover = slice(0, N_DISCOVER)
    heldout = slice(N_DISCOVER, None)

    def metric_fn(logits):
        return utils.agreement_metric(logits, are_id, is_id)

    with t.no_grad():
        m_clean = metric_fn(model(clean_tokens))
        m_corrupt = metric_fn(model(corrupt_tokens))
    print(model.to_string(clean_tokens[0]), "|", model.to_string(corrupt_tokens[0]))
    print(
        f"{len(clean_tokens)} prompt pairs: {N_DISCOVER} to find the graph, {len(clean_tokens) - N_DISCOVER} held out"
    )
    print(
        f"metric: clean {m_clean.mean():.2f}, corrupt {m_corrupt.mean():.2f}; plural beats singular on "
        f"{(m_clean > 0).float().mean():.0%} of clean prompts; singular beats plural on "
        f"{(m_corrupt < 0).float().mean():.0%} of corrupt ones"
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the SAEs explain most of the residual, but not all of it. Of the total effect
$m_{\text{clean}} - m_{\text{corrupt}}$, what fraction at a middle layer will be carried by the error node rather than
by the features?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sae_nodes_with_error`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return the SAE's feature activations `sae.encode(resid)` and the error node `resid - sae.decode(features)`. They must
add back to the residual exactly: `sae.decode(features) + error == resid`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def sae_nodes_with_error(sae, resid: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Split `resid` (batch, seq, d_model) into SAE features (batch, seq, d_sae) and an error node like `resid`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    features = sae.encode(resid)
    error = resid - sae.decode(features)
    return features, error
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sae_nodes_with_error(sae_nodes_with_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Two lines: encode, then subtract the decoded features from the residual.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    clean_resid = utils.resid_cache(model, clean_tokens)
    corrupt_resid = utils.resid_cache(model, corrupt_tokens)
    rows = []
    for layer in (0, 4, 8, 11):
        f, e = sae_nodes_with_error(saes[layer], clean_resid[layer][:, 2:])
        x = clean_resid[layer][:, 2:]
        rows.append(
            {
                "layer": layer,
                "features active per token (L0)": (f > 0).float().sum(-1).mean().item(),
                "||error|| / ||residual||": (e.norm(dim=-1) / x.norm(dim=-1)).mean().item(),
                "max |decode + error - residual|": (saes[layer].decode(f) + e - x).abs().max().item(),
            }
        )
    display(pd.DataFrame(rows).set_index("layer").round(4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `layer_node_scores`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

For one layer, given the clean and corrupt residuals and `grad`, the gradient of the metric with respect to this
layer's residual (all of shape `(batch, seq, d_model)`), return

- `feature_scores` of shape `(seq, d_sae)`: for each position and feature,
  $(f_i^{\text{clean}} - f_i^{\text{corrupt}})\,(\text{grad}\cdot W_{dec,i})$ averaged over the batch;
- `error_scores` of shape `(seq,)`: $(\varepsilon^{\text{clean}} - \varepsilon^{\text{corrupt}})\cdot\text{grad}$,
  averaged over the batch.

The test checks a property that must hold: the scores at each position add up to
$(x^{\text{clean}} - x^{\text{corrupt}})\cdot\text{grad}$, because the nodes are an exact decomposition of the residual.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def layer_node_scores(sae, clean_resid: t.Tensor, corrupt_resid: t.Tensor, grad: t.Tensor):
    """Attribution score of every feature (seq, d_sae) and error node (seq,) at one layer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    f_clean, e_clean = sae_nodes_with_error(sae, clean_resid)
    f_corrupt, e_corrupt = sae_nodes_with_error(sae, corrupt_resid)
    feature_scores = ((f_clean - f_corrupt) * (grad @ sae.W_dec.T)).mean(0)
    error_scores = ((e_clean - e_corrupt) * grad).sum(-1).mean(0)
    return feature_scores, error_scores
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_layer_node_scores(layer_node_scores)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`grad @ sae.W_dec.T` has shape `(batch, seq, d_sae)`: the gradient projected onto every decoder row. Multiply it by the
change in feature activations and average over the batch (dimension 0). For the error node, multiply by `grad` and sum
over `d_model`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell is given. It runs the model on the corrupt prompts with the embeddings moved a fraction $\alpha$ of the
way to the clean ones, collects the gradient of $m$ at every layer, averages over the midpoints of $10$ intervals, and
scores every layer with your `layer_node_scores`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def ig_node_scores(model, saes, clean_tokens, corrupt_tokens, metric_fn, steps: int = 10):
    """Integrated-gradient scores for every node: (list over layers of (seq, d_sae), error scores (layers, seq))."""
    grads = None
    for k in range(steps):
        step_grads = utils.resid_gradients_at(model, clean_tokens, corrupt_tokens, (k + 0.5) / steps, metric_fn)
        grads = step_grads if grads is None else {layer: grads[layer] + step_grads[layer] for layer in grads}
    clean = utils.resid_cache(model, clean_tokens)
    corrupt = utils.resid_cache(model, corrupt_tokens)
    feature_scores, error_scores = [], []
    for layer, sae in enumerate(saes):
        f_scores, e_scores = layer_node_scores(sae, clean[layer], corrupt[layer], grads[layer] / steps)
        feature_scores.append(f_scores)
        error_scores.append(e_scores)
    return feature_scores, t.stack(error_scores)


if MAIN:
    feature_scores, error_scores = ig_node_scores(
        model, saes, clean_tokens[discover], corrupt_tokens[discover], metric_fn
    )
    total_effect = (m_clean[discover] - m_corrupt[discover]).mean().item()
    layer_table = pd.DataFrame(
        {
            "features": [s.sum().item() for s in feature_scores],
            "error nodes": error_scores.sum(1).tolist(),
        }
    )
    layer_table["total"] = layer_table["features"] + layer_table["error nodes"]
    layer_table["error share"] = layer_table["error nodes"] / layer_table["total"]
    print(f"total effect m_clean - m_corrupt = {total_effect:.2f}")
    display(layer_table.round(3))

    fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    ax.bar(layer_table.index, layer_table["features"], color="#2a6f97", label="feature nodes")
    ax.bar(
        layer_table.index,
        layer_table["error nodes"],
        bottom=layer_table["features"],
        color="#c8553d",
        label="error nodes",
    )
    ax.axhline(total_effect, color="gray", ls="--", lw=1, label="total effect")
    ax.set(
        xlabel="layer",
        ylabel="attributed effect on the metric",
        xticks=range(12),
        title="Who carries the effect at each layer",
    )
    ax.legend(frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/layer_attribution.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Each layer's nodes are a complete decomposition of that layer's residual, so every layer's bar adds up to about the
same total effect (7.90 on these prompts). What changes from layer to layer is who carries it. The error share (the red part) is 5% at layer 0, where the SAE reconstructs token embeddings almost
exactly (the error's norm is 5% of the residual's), 12% to 22% in layers 2 to 9, and 38% at layer 10. The
per-layer totals don't all equal the total effect: they run from 3.2 (layer 4) to 9.1 (layer 0). Each is a first-order
estimate of replacing a whole layer's residual at once, and the model isn't linear. So read the bars as shares, not as
exact amounts. Your prediction should have been judged against the middle layers: about an eighth to a fifth of the
effect is carried by the error node there, not none and not most of it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Does the score mean what it says?** A node's score is a first-order estimate of what patching that one node would
do. Patching it for real is cheap for a handful of nodes: put the corrupt activation of one feature at one position
into the clean run and see how far $m$ falls. The cell below does that for the 25 highest-scoring nodes and 25 random
active ones, and compares.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    check_prompts = slice(0, 60)
    flat_scores = t.cat([s.flatten() for s in feature_scores])
    top_flat = flat_scores.abs().topk(25).indices
    active_flat = (flat_scores.abs() > 1e-3).nonzero().squeeze(1)
    generator = t.Generator().manual_seed(0)
    random_flat = active_flat[t.randperm(len(active_flat), generator=generator)[:25]]
    seq_len, d_sae = feature_scores[0].shape

    def flat_to_node(index: int) -> tuple[int, int, int]:
        layer, rest = divmod(index, seq_len * d_sae)
        position, feature = divmod(rest, d_sae)
        return layer, position, feature

    nodes_checked = [flat_to_node(i) for i in t.cat([top_flat, random_flat]).tolist()]
    exact_effects = utils.exact_node_effects(
        model, saes, clean_tokens[check_prompts], corrupt_tokens[check_prompts], nodes_checked, metric_fn
    )
    check_scores, _ = ig_node_scores(
        model, saes, clean_tokens[check_prompts], corrupt_tokens[check_prompts], metric_fn, steps=10
    )
    estimates = t.stack([check_scores[layer][position, feature] for layer, position, feature in nodes_checked]).cpu()
    pearson = np.corrcoef(estimates.numpy(), exact_effects.cpu().numpy())[0, 1]
    print(f"Pearson correlation of IG score with exact patching over {len(nodes_checked)} nodes: {pearson:.3f}")

    fig, ax = plt.subplots(figsize=(5.2, 5), constrained_layout=True)
    ax.scatter(exact_effects.cpu()[:25], estimates[:25], color="#2a6f97", label="top 25 by score")
    ax.scatter(exact_effects.cpu()[25:], estimates[25:], color="#c8553d", label="25 random active nodes")
    ax.axline((0, 0), slope=1, color="gray", lw=1)
    ax.set(xlabel="exact patching effect", ylabel="IG score", title="Node scores against exact patching")
    ax.legend(frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/node_check.png" width="500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The scores are the right size and in the right order, but not exact: the correlation over the 50 nodes is 0.86.
The 25 random active nodes cluster near 0 on both axes, so the score separates nodes that matter from nodes that
don't. The top nodes mostly sit above the line, so the score overstates a single node's patching effect. That's
expected: when you patch one node the rest of the clean run can compensate, and the gradient doesn't know. Use the
scores to choose nodes and the patching to test them.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `threshold_feature_graph`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

A **graph** is the set of nodes whose score has absolute value at least `tau`. Return one boolean mask per layer with
the shape of that layer's scores `(seq, d_sae)`, and one boolean mask for the error nodes `(layers, seq)`. Negative
scores count: a node that hurts the behaviour is as much part of the circuit as one that helps.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def threshold_feature_graph(feature_scores: list[t.Tensor], error_scores: t.Tensor, tau: float):
    """Boolean node masks for |score| >= tau: (list of (seq, d_sae) masks, (layers, seq) error mask)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return [s.abs() >= tau for s in feature_scores], error_scores.abs() >= tau
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_threshold_feature_graph(threshold_feature_graph)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One comparison per tensor: `scores.abs() >= tau`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

TAU = 0.01
if MAIN:
    rows = []
    for tau in (TAU / 4, TAU / 2, TAU, 2 * TAU, 4 * TAU):
        masks, err_mask = threshold_feature_graph(feature_scores, error_scores, tau)
        rows.append({"tau": tau, "feature nodes": sum(int(m.sum()) for m in masks), "error nodes": int(err_mask.sum())})
    display(pd.DataFrame(rows).set_index("tau"))
    graph_masks, graph_err_mask = threshold_feature_graph(feature_scores, error_scores, TAU)
    n_graph = sum(int(m.sum()) for m in graph_masks)
    per_layer = [int(m.sum()) for m in graph_masks]
    print(
        f"graph at tau = {TAU}: {n_graph} feature nodes, {int(graph_err_mask.sum())} error nodes; per layer {per_layer}"
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `skip_edge_scores`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Nodes say *what* matters. **Edges** say how a feature at one layer feeds a feature at the next. The cleanest part of an
edge in the residual stream is the **skip connection**: layer $l$'s residual is added into layer $l+1$'s, so a source
feature $u$ writes along $W_{dec,u}$ and a downstream feature $d$ reads along its encoder column $W_{enc,d}$ (only if it
is active, since the encoder has a ReLU). Along that path, the effect of $u$ through $d$ on the metric is

$$\text{edge}(u \to d) = \Delta f_u \,\big(W_{dec,u}\cdot W_{enc,d}\big)\; \mathbb{1}[f_d > 0]\; \frac{\partial m}{\partial f_d},$$

averaged over prompts, where $\Delta f_u$ is the change in the source between the clean and the corrupt run and
$\partial m/\partial f_d$ is the downstream node's own gradient (you computed it inside `layer_node_scores`).

Return the `(sources, targets)` matrix. The inputs are `delta_up` `(batch, sources)`, `W_dec_up` `(sources, d_model)`,
`W_enc_down` `(d_model, targets)`, `gate` `(batch, targets)` (1 where the target is active in the clean run) and
`grad_down` `(batch, targets)`.

This is only the skip path. It leaves out what layer $l$'s attention and MLP add on the way, so these edge scores are a
lower-level piece of the full edge, not all of it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def skip_edge_scores(
    delta_up: t.Tensor, W_dec_up: t.Tensor, W_enc_down: t.Tensor, gate: t.Tensor, grad_down: t.Tensor
) -> t.Tensor:
    """Skip-path effect of every source feature on every target feature, averaged over the batch."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    weights = W_dec_up @ W_enc_down
    per_prompt = delta_up[:, :, None] * weights[None] * (gate * grad_down)[:, None, :]
    return per_prompt.mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_skip_edge_scores(skip_edge_scores)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`W_dec_up @ W_enc_down` is the `(sources, targets)` matrix of dot products. Multiply it by `delta_up[:, :, None]` and by
`(gate * grad_down)[:, None, :]` to get one matrix per prompt, then average over the batch.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    EDGE_LAYER, EDGE_POSITION = 7, 2  # the subject token, from layer 7's features into layer 8's
    edge_grads = None
    for k in range(10):
        step = utils.resid_gradients_at(
            model, clean_tokens[discover], corrupt_tokens[discover], (k + 0.5) / 10, metric_fn
        )
        edge_grads = step if edge_grads is None else {layer: edge_grads[layer] + step[layer] for layer in step}
    grad_down_resid = edge_grads[EDGE_LAYER + 1][:, EDGE_POSITION] / 10
    sources = feature_scores[EDGE_LAYER][EDGE_POSITION].abs().topk(30).indices
    targets = feature_scores[EDGE_LAYER + 1][EDGE_POSITION].abs().topk(10).indices
    sae_up, sae_down = saes[EDGE_LAYER], saes[EDGE_LAYER + 1]
    f_up_clean = sae_up.encode(clean_resid[EDGE_LAYER][discover][:, EDGE_POSITION])
    f_up_corrupt = sae_up.encode(corrupt_resid[EDGE_LAYER][discover][:, EDGE_POSITION])
    f_down_clean = sae_down.encode(clean_resid[EDGE_LAYER + 1][discover][:, EDGE_POSITION])
    edges = skip_edge_scores(
        (f_up_clean - f_up_corrupt)[:, sources],
        sae_up.W_dec[sources],
        sae_down.W_enc[:, targets],
        (f_down_clean[:, targets] > 0).float(),
        grad_down_resid @ sae_down.W_dec[targets].T,
    )
    node_scores = feature_scores[EDGE_LAYER + 1][EDGE_POSITION][targets]
    table = pd.DataFrame(
        {
            "target feature": targets.tolist(),
            "node score": node_scores.tolist(),
            "skip edges from the 30 top sources": edges.sum(0).tolist(),
            "strongest source": sources[edges.abs().argmax(0)].tolist(),
            "its edge": edges.gather(0, edges.abs().argmax(0)[None])[0].tolist(),
        }
    )
    display(table.round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The table is for the subject token, from the top 30 features at layer 7 into the top 10 at layer 8. One source,
feature 21731, is the strongest input to three of the ten targets (0.14 into feature 8952, 0.09 into 3019 and 0.06 into
1919), so a few features at layer 7 feed several of layer 8's. The skip edges are the right size to matter: for
feature 8952 the 30 sources together give 0.20 against a node score of 0.25.

They are not a decomposition of the node score, though. For feature 2087 the skip edges sum to 0.23 against a node score
of 0.05, and for 19093 they sum to 0.03 against 0.12. Layer 7's attention and MLP also write into layer 8's
residual, and the skip path alone leaves them out, so use the edges to rank connections, not to account for the total.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `restrict_to_graph`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

To test a graph we run the model **only on the graph**: every node outside it is replaced by its value from the corrupt
run. Write the replacement for one layer. Given the clean-run residual `resid` `(batch, seq, d_model)`, boolean masks
`keep_features` `(seq, d_sae)` and `keep_error` `(seq,)`, and the corrupt run's features and error at this layer,
return the new residual: decoded features (kept ones from `resid`'s own encoding, the others from the corrupt run)
plus the error (kept or corrupt).

The tests check three limits. The full graph gives back `resid`. The empty graph gives the corrupt residual. A single
kept feature changes only its own position and only along its decoder row.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def restrict_to_graph(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error):
    """The layer's residual with every node outside the graph replaced by its corrupt-run value."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    features, error = sae_nodes_with_error(sae, resid)
    features = t.where(keep_features, features, corrupt_features)
    error = t.where(keep_error[..., None], error, corrupt_error)
    return sae.decode(features) + error
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_restrict_to_graph(restrict_to_graph)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compute `features, error = sae_nodes_with_error(sae, resid)`, then `t.where(mask, kept, corrupt)` on each. The error
mask has one entry per position, so add a trailing dimension before using it on `(batch, seq, d_model)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The next cell is given. `graph_metric` runs the model on the clean prompts and applies `restrict_to_graph` at every
layer, so a node outside the graph is pinned to the corrupt run and a node inside the graph is free to respond.
**Faithfulness** is the share of the clean-minus-corrupt metric that the graph recovers:

$$F = \frac{m_{\text{graph}} - m_{\text{empty}}}{m_{\text{full}} - m_{\text{empty}}}$$

(means over prompts), so the empty graph scores 0 and the full model scores 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


class GraphRunner:
    """Runs GPT-2 on one set of prompts with only a graph's nodes free; everything else is pinned to the corrupt run."""

    def __init__(self, model, saes, clean_tokens, corrupt_tokens, metric_fn):
        self.model, self.saes, self.tokens, self.metric_fn = model, saes, clean_tokens, metric_fn
        corrupt = utils.resid_cache(model, corrupt_tokens)
        self.corrupt_nodes = [sae_nodes_with_error(sae, corrupt[layer]) for layer, sae in enumerate(saes)]
        clean = utils.resid_cache(model, clean_tokens)
        self.moved = [
            ((f_c - f_k).abs().mean(0) > 0)
            for (f_c, _), (f_k, _) in zip(
                [sae_nodes_with_error(s, clean[i]) for i, s in enumerate(saes)], self.corrupt_nodes
            )
        ]
        with t.no_grad():
            self.m_full = metric_fn(model(clean_tokens)).mean().item()
        self.m_empty = self.run(
            [m.new_zeros(m.shape, dtype=t.bool) for m in self.moved],
            t.zeros(len(saes), clean_tokens.shape[1], dtype=t.bool, device=clean_tokens.device),
        )

    @t.inference_mode()
    def run(self, masks, error_mask) -> float:
        def hook(resid, hook):
            layer = hook.layer()
            f_k, e_k = self.corrupt_nodes[layer]
            return restrict_to_graph(self.saes[layer], resid, masks[layer], error_mask[layer], f_k, e_k)

        hooks = [(f"blocks.{layer}.hook_resid_pre", hook) for layer in range(len(self.saes))]
        return self.metric_fn(self.model.run_with_hooks(self.tokens, fwd_hooks=hooks)).mean().item()

    def faithfulness(self, masks, error_mask) -> float:
        return (self.run(masks, error_mask) - self.m_empty) / (self.m_full - self.m_empty)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `random_graph_like`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A faithfulness of 70% means nothing until you know what a graph of the same size would do by chance.
Return a random list of masks with exactly as many `True` entries in total as `masks` has, drawn without replacement
from the nodes that are `True` in `pool` (the nodes that differ between the clean and the corrupt run; pinning a node
that doesn't differ changes nothing). Use the given `generator`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def random_graph_like(masks: list[t.Tensor], pool: list[t.Tensor], generator: t.Generator) -> list[t.Tensor]:
    """A random graph with as many feature nodes as `masks`, drawn from the nodes in `pool`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    total = sum(int(m.sum()) for m in masks)
    flat_pool = t.cat([p.flatten() for p in pool])
    candidates = flat_pool.nonzero().squeeze(1)
    chosen = candidates[t.randperm(len(candidates), generator=generator)[:total]]
    flat = t.zeros_like(flat_pool)
    flat[chosen] = True
    return [piece.reshape(m.shape) for piece, m in zip(flat.split([m.numel() for m in masks]), masks)]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_random_graph_like(random_graph_like)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Flatten the pool into one boolean vector, take the indices of its `True` entries, shuffle them with
`t.randperm(..., generator=generator)`, keep the first `total`, and reshape back, one mask per layer.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The signature result.** For graphs of growing size, the cell below reports faithfulness on the **held-out**
prompts. At each size $k$ the graph is the $k$ highest-scoring feature nodes from the discovery prompts, either alone or
together with every error node. Next to it, 20 random graphs of the same size (with every error node) and the
"error nodes only" graph.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    runner = GraphRunner(model, saes, clean_tokens[heldout], corrupt_tokens[heldout], metric_fn)
    all_err = t.ones(12, clean_tokens.shape[1], dtype=t.bool, device=device)
    no_err = ~all_err
    flat_abs = t.cat([s.abs().flatten() for s in feature_scores])
    ranked = flat_abs.sort(descending=True).values
    pool = [m.to(device) for m in runner.moved]
    print(f"{sum(int(p.sum()) for p in pool)} feature nodes differ between the clean and corrupt runs")
    sizes = [10, 30, 100, 300, 1000, 3000, 10000]

    def top_k_graph(k: int):
        tau = ranked[k - 1].item()
        return [(s.abs() >= tau).to(device) for s in feature_scores]

    random_generator = t.Generator().manual_seed(0)
    top_alone, top_with_err, random_runs = [], [], []
    for k in sizes:
        graph = top_k_graph(k)
        top_alone.append(runner.faithfulness(graph, no_err))
        top_with_err.append(runner.faithfulness(graph, all_err))
        random_runs.append(
            [runner.faithfulness(random_graph_like(graph, pool, random_generator), all_err) for _ in range(20)]
        )
    error_only = runner.faithfulness([p.new_zeros(p.shape) for p in pool], all_err)
    random_runs = np.array(random_runs)
    print(f"error nodes only: faithfulness {error_only:.2f}")
    display(
        pd.DataFrame(
            {
                "top-k features": top_alone,
                "top-k + error nodes": top_with_err,
                "random mean": random_runs.mean(1),
                "random max": random_runs.max(1),
            },
            index=pd.Index(sizes, name="k feature nodes"),
        ).round(3)
    )

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.fill_between(
        sizes,
        random_runs.min(1),
        random_runs.max(1),
        color="#999999",
        alpha=0.35,
        label="20 random graphs + error nodes (min to max)",
    )
    ax.plot(sizes, random_runs.mean(1), color="#666666", lw=1)
    ax.plot(sizes, top_with_err, "o-", color="#2a6f97", label="top-k features + error nodes")
    ax.plot(sizes, top_alone, "s--", color="#d18f00", label="top-k features alone")
    ax.axhline(error_only, color="#c8553d", ls=":", label="error nodes only")
    ax.axhline(1.0, color="black", lw=0.5)
    ax.set(
        xscale="log",
        xlabel="feature nodes in the graph",
        ylabel="faithfulness on held-out prompts",
        ylim=(-0.2, 1.2),
        title="Faithfulness against graph size",
    )
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/faithfulness_vs_size.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

**The error nodes alone** (dotted line) recover 57% of the clean-minus-corrupt gap. That is far more than the 5% to 38%
per-layer shares in the attribution, because a layer's error node carries along everything the earlier layers' features
didn't explain, so errors at different layers overlap rather than add.

**Features on top of the errors.** The blue line is the top-$k$ feature nodes plus all error nodes. It is 60% at
$k = 10$, 75% at 1,000 and 97% at 10,000. The gain over the error-only baseline is small for graphs of dozens of
nodes: at this dictionary size and layer-wise decomposition, a faithful account needs thousands of feature nodes, not a dozen.
The 575-node graph at `TAU` recovers 70% on the held-out prompts.

**Random graphs of the same size** (grey band) don't help: with the error nodes they stay at about 57% for small graphs
and fall to 32% at 10,000 nodes, because a random mix of clean and corrupt features is less consistent than a fully
corrupt one. The gap between the blue line and the grey band is what the attribution scores add, and it is large only
from about 1,000 nodes up.

**Features alone** (dashed orange) recover under 14% even at 10,000 nodes: leave out the error nodes and the model falls
apart, which is why they are nodes in the graph and not a footnote.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Try it yourself.** Write your own agreement template (a different preposition, or a noun the lesson doesn't use),
build clean and corrupt prompts of equal length with `model.to_tokens`, and rerun `ig_node_scores`. Which layers carry
it? Does your own graph, built on prepositional-phrase prompts, still work on yours?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    master_runner_faithfulness = runner.faithfulness([m.to(device) for m in graph_masks], all_err)
    graph_random = [
        runner.faithfulness(random_graph_like([m.to(device) for m in graph_masks], pool, random_generator), all_err)
        for _ in range(20)
    ]
    print(
        f"the graph at tau = {TAU} ({n_graph} feature nodes + all error nodes): "
        f"faithfulness {master_runner_faithfulness:.2f} "
        f"on held-out prompts; 20 random graphs of that size: mean {np.mean(graph_random):.2f}, "
        f"max {np.max(graph_random):.2f}"
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ SHIFT
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
SHIFT (Sparse Human-Interpretable Feature Trimming) uses a feature circuit for a different job: removing a shortcut
from a classifier. The setting is Bias in Bios: biographies labelled with a profession and a gender. We take two
professions, professor and nurse, and train a classifier on **only male professors and female nurses**, so gender
predicts the label 100% of the time in training. The classifier is a linear probe on GPT-2's layer-8 residual stream,
averaged over each biography's tokens.

The test set is balanced: 250 biographies in each of the four profession-and-gender groups. The number that matters is
the accuracy on the **worst group**. A probe that reads gender will fail on female professors and male nurses.

SHIFT's steps are the ones below. (1) Attribute the probe to SAE features. (2) A human reads the top features and picks
the ones that are about the spurious attribute. (3) Ablate those features and retrain the probe on the same biased data.
Step 2 is the point of the method: the attribution ranks features, and only a person can say which of them are *about
gender* rather than *about being a professor*.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `train_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Fit a logistic-regression probe $p(y=1) = \sigma(x\cdot w + b)$ by full-batch Adam (300 steps, learning rate 0.05, and
weight decay `1e-3` on `w`) on binary cross-entropy. Standardise the columns of `x` first, so the optimiser sees unit
scales, and return `w` and `b` **in the original units** so that `x @ w + b` works on raw activations.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def train_probe(x: t.Tensor, y: t.Tensor, steps: int = 300) -> tuple[t.Tensor, t.Tensor]:
    """Logistic-regression probe on raw activations: returns (w (d,), b scalar) with logit = x @ w + b."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    w = t.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = t.zeros((), device=x.device, requires_grad=True)
    optimizer = t.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(z @ w + b, y.float()) + 1e-3 * (w**2).sum()
        loss.backward()
        optimizer.step()
    w_raw = (w / std).detach()
    return w_raw, (b - w_raw @ mean).detach()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_probe(train_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

On standardised inputs $z = (x - \mu)/\sigma$ the logit is $z\cdot w + b = x\cdot(w/\sigma) + (b - (w/\sigma)\cdot\mu)$.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    SHIFT_LAYER = 8
    train_texts, train_prof, train_gender = utils.bios_slice("train", max_per_group=1000)
    test_texts, test_prof, test_gender = utils.bios_slice("test", max_per_group=250)
    biased = ((train_prof == 1) & (train_gender == 0)) | ((train_prof == 0) & (train_gender == 1))
    biased_texts = [text for text, keep in zip(train_texts, biased.tolist()) if keep]
    sae_shift = saes[SHIFT_LAYER]
    x_train, f_train = utils.pooled_bios_activations(model, sae_shift, biased_texts, SHIFT_LAYER)
    x_test, f_test = utils.pooled_bios_activations(model, sae_shift, test_texts, SHIFT_LAYER)
    y_train, g_train = train_prof[biased].to(device), train_gender[biased].to(device)
    y_test, g_test = test_prof.to(device), test_gender.to(device)
    print(
        f"{len(biased_texts)} biased training bios (male professors, female nurses);",
        f"{len(test_texts)} balanced test bios",
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the probe sees only male professors and female nurses. On the balanced test set, what
will its accuracy be on female professors and on male nurses: near 90%, near chance, or far below chance?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_and_retrain`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Remove the chosen features from the pooled residual, retrain a probe on the ablated **biased** training set, and
evaluate on the ablated **balanced** test set. Ablating feature $i$ subtracts its contribution
`f[:, i:i+1] * W_dec[i]` from `x` (the pooled feature activation times its decoder row; pooling commutes with the
linear decoder, so this removes exactly that feature's share of the average residual).

Return a dict with `"accuracy"` (all test examples) and `"worst_group_accuracy"` (the lowest accuracy over the four
combinations of test label and test gender).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def ablate_and_retrain(x_train, y_train, f_train, W_dec, ablate_ids, x_test, y_test, f_test, g_test) -> dict:
    """Ablate `ablate_ids`, retrain the probe on the biased set, and report test accuracy and worst-group accuracy."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    ids = list(ablate_ids)
    if ids:
        x_train = x_train - f_train[:, ids] @ W_dec[ids]
        x_test = x_test - f_test[:, ids] @ W_dec[ids]
    w, b = train_probe(x_train, y_train)
    correct = ((x_test @ w + b) > 0).long() == y_test.long()
    groups = [
        correct[(y_test == label) & (g_test == gender)].float().mean().item() for label in (0, 1) for gender in (0, 1)
    ]
    return {"accuracy": correct.float().mean().item(), "worst_group_accuracy": min(groups), "groups": groups}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_and_retrain(ablate_and_retrain)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`f_train[:, ids] @ W_dec[ids]` is the summed contribution of the chosen features, shape `(n, d_model)`. Subtract it from
the training and the test activations, call `train_probe`, and group the test predictions by `(label, gender)`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    W_dec_shift = sae_shift.W_dec.detach()

    def shift_eval(ids):
        return ablate_and_retrain(x_train, y_train, f_train, W_dec_shift, ids, x_test, y_test, f_test, g_test)

    baseline = shift_eval([])
    group_names = ["nurse, male", "nurse, female", "professor, male", "professor, female"]
    display(pd.DataFrame({"accuracy": baseline["groups"]}, index=group_names).round(3).T)
    print(f"baseline probe: accuracy {baseline['accuracy']:.3f}, worst group {baseline['worst_group_accuracy']:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The probe is almost perfect where gender and profession agree (99% on female nurses and male professors) and gets only
58% and 60% on male nurses and female professors. That is the shortcut at work: its overall accuracy of 79% hides a worst
group at 58%. It isn't far below chance, because the biographies also contain real profession evidence (words like
nursing and research) that the probe uses too.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `probe_feature_attribution`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A feature $i$ moves the probe's logit by $(w\cdot W_{dec,i})\,f_i$. A feature that gets used for the shortcut is one that
moves the logit differently for the two classes. Return, for every feature, its **class contrast**
$$s_i = (w\cdot W_{dec,i})\,\big(\bar f_i^{\,y=1} - \bar f_i^{\,y=0}\big),$$
where $\bar f_i^{\,y}$ is the mean pooled activation over the examples with label $y$. Shape `(d_sae,)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def probe_feature_attribution(w: t.Tensor, W_dec: t.Tensor, features: t.Tensor, labels: t.Tensor) -> t.Tensor:
    """Per-feature class contrast: (w . W_dec_i) * (mean f_i on label 1 - mean f_i on label 0)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    contrast = features[labels == 1].mean(0) - features[labels == 0].mean(0)
    return (W_dec @ w) * contrast
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_probe_feature_attribution(probe_feature_attribution)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`W_dec @ w` has one entry per feature. The class contrast is a difference of two means over rows of `features`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Read the features.** The cell below ranks the features and shows, for the top 20, the tokens they fire on most and
their three best examples (the six tokens up to and including the firing one). Your job is the step no algorithm does
for SHIFT: decide which of these are about gender.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    w_probe, b_probe = train_probe(x_train, y_train)
    shift_scores = probe_feature_attribution(w_probe, W_dec_shift, f_train, y_train)
    top_features = shift_scores.abs().topk(20).indices.tolist()
    contexts = utils.feature_contexts(model, sae_shift, biased_texts, top_features, SHIFT_LAYER)
    for rank, feature in enumerate(top_features):
        info = contexts[feature]
        examples = " | ".join(f"{piece.strip()!r}" for _, piece in info["examples"][:3])
        print(
            f"{rank:2d}  feature {feature:5d}  score {shift_scores[feature]:+.3f}  tokens {info['tokens']}  {examples}"
        )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Put the feature IDs you think are about gender in the next cell, in your order of preference. Choose as many or
as few as you like. We'll use your list for the experiment below. The quiz gives everyone the same five IDs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
gender_features: list[int] = []  # for example [12345, 6789]
# END EXERCISE
# SOLUTION
gender_features: list[int] = [600, 19874, 23063, 18206, 17209, 14175, 17268, 17713, 12146, 15543]
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Compare your choice with 20 random features and with the top 20 features **without reading them**.
Can you get as much of a gain with a shorter list? Watch both the overall accuracy and the worst group's accuracy.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    chosen = shift_eval(gender_features)
    unread = shift_eval(top_features)
    random_results = []
    generator = t.Generator().manual_seed(0)
    for _ in range(10):
        ids = t.randperm(sae_shift.cfg.d_sae, generator=generator)[:20].tolist()
        random_results.append(shift_eval(ids)["worst_group_accuracy"])
    bars = {
        "no ablation": baseline["worst_group_accuracy"],
        f"your {len(gender_features)} gender features": chosen["worst_group_accuracy"],
        "20 random (mean)": float(np.mean(random_results)),
        "top 20 unread": unread["worst_group_accuracy"],
    }
    accuracies = [baseline["accuracy"], chosen["accuracy"], np.nan, unread["accuracy"]]
    display(
        pd.DataFrame({"worst-group accuracy": list(bars.values()), "accuracy": accuracies}, index=list(bars)).round(3)
    )
    print(f"20 random features: worst group {min(random_results):.3f} to {max(random_results):.3f} over 10 draws")

    fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
    ax.bar(list(bars), list(bars.values()), color=["#999999", "#2a6f97", "#d18f00", "#c8553d"])
    ax.scatter([2] * len(random_results), random_results, color="black", s=12, zorder=3, label="each random draw")
    ax.set(ylim=(0, 1), ylabel="worst-group accuracy", title="SHIFT on Bias in Bios")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/shift_worst_group.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

In our worked example we chose ten features. Removing them and retraining lifted worst-group accuracy from 0.584 to
0.688 and overall accuracy from 0.791 to 0.847. Removing 20 random features barely moved the worst group (0.580 to
0.584 over ten draws). Your second bar depends on which features you picked. If you left the list empty, it should
match the first bar.

The surprise is that taking the top 20 **without reading them** did better still (0.732 and 0.859). Did the ranking
help, or did we simply remove twice as many features? To separate those effects, compare your picks with the same
number of top-ranked and random features. If you change your choices after seeing the results, check the final lists on fresh
balanced biographies.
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
Five questions about runs you haven't seen. For each one, the cell after it shows the change in code; don't run it
until you've answered.

1. Answer every question in `my_answers` below, with one sentence of reasoning in `my_reasons`.
2. Run the cell to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers and what a good mental model would have said.

Interval questions give full points for the right interval and nothing for any other.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy, five intervals): a gentler readout

**From the lesson.** With $\kappa = 3$ the toy's largest EAP error was 5.0, while IG's was
0.003.

**This question changes.** The readout saturates more slowly.

```diff
- KAPPA = 3.0
+ KAPPA = 1.0
```

**Question.** What is EAP's largest error over the 24 edges now?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.7 | 0.7 to 1.5 | 1.5 to 3 | 3 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q2 (Medium, five intervals): a stricter threshold

**From the lesson.** At `TAU` the graph had 575 feature nodes.

**This question changes.** The threshold is doubled.

```diff
- graph_masks, graph_err_mask = threshold_feature_graph(feature_scores, error_scores, TAU)
+ graph_masks, graph_err_mask = threshold_feature_graph(feature_scores, error_scores, 2 * TAU)
```

**Question.** How many feature nodes does the graph have?

| a | b | c | d | e |
|---|---|---|---|---|
| fewer than 100 | 100 to 250 | 250 to 500 | 500 to 1,000 | 1,000 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium, five intervals): a relative clause

**From the lesson.** The graph at `TAU` plus all error nodes had faithfulness 0.70 on held-out
prepositional-phrase prompts.

**This question changes.** You keep that graph, but test it on 150 prompts where a relative clause sits between the
subject and the verb ("The keys that I saw ..."), with new clean and corrupt runs.

```diff
- utils.agreement_prompts(model, "prep", n=300)
+ utils.agreement_prompts(model, "rel", n=150)
```

**Question.** What is the graph's faithfulness on those prompts?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.4 | 0.4 to 0.6 | 0.6 to 0.8 | 0.8 to 0.9 | 0.9 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Hard, five intervals): two steps instead of ten

**From the lesson.** With 10 steps the scores correlated with exact patching at 0.86 over the 50 checked nodes.

**This question changes.** You integrate over 2 steps.

```diff
- ig_node_scores(..., metric_fn, steps=10)
+ ig_node_scores(..., metric_fn, steps=2)
```

**Question.** What is the Pearson correlation with exact patching over the same 50 nodes?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.8 | 0.8 to 0.9 | 0.9 to 0.97 | 0.97 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard, five intervals): only five features

**From the lesson.** Removing the ten features in the worked example lifted worst-group accuracy from
0.584 to 0.688. Your own list may have given a different result.

**This question changes.** Keep the same data and retraining procedure, but remove only the first five
features from the worked example. Use the fixed IDs below, whatever you chose in Part 3.

```diff
- shift_eval([600, 19874, 23063, 18206, 17209, 14175, 17268, 17713, 12146, 15543])
+ shift_eval([600, 19874, 23063, 18206, 17209])
```

**Question.** What is the worst-group accuracy?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.6 | 0.6 to 0.7 | 0.7 to 0.8 | 0.8 or more |

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {  # Q1-Q5: "a" to "e"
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
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("c", points=1),
        "Q2": Interval("c", points=2),
        "Q3": Interval("c", points=2),
        "Q4": Interval("b", points=3),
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

**c, 0.7 to 1.5** (1 point). EAP's largest error at $\kappa = 1$ is 1.04, down from 5.0 at $\kappa = 3$.

Edge 1 to 1 starts at receiver 0 and the $\tanh$ is steepest there. The gradient estimate $2 \cdot 1 \cdot 1 = 2.0$
overshoots the exact 0.96 by 1.04. A gentler readout shrinks the error but doesn't remove it: EAP fails wherever the
readout curves between the clean and the corrupt value.
</details>

<details>
<summary>Reveal Q2</summary>

**c, 250 to 500** (2 points). Doubling the threshold leaves 390 feature nodes, down from 575.

The scores have a heavy tail: halving the threshold gives 910 nodes and quartering it gives 1,380, so every
doubling removes about a third of the nodes. Few nodes dominate, but there is no sharp edge to cut at.
</details>

<details>
<summary>Reveal Q3</summary>

**c, 0.6 to 0.8** (2 points). The graph recovers 0.69 of the behaviour on relative-clause prompts, against 0.70 on the
prepositional ones.

The graph transfers about as well as it holds on its own task. The subject token, and the error nodes that supply about
0.57 of the effect, don't depend on the template, so a high transfer number is partly that baseline. The margin over
it is what the graph's feature nodes add.
</details>

<details>
<summary>Reveal Q4</summary>

**b, 0.5 to 0.8** (3 points). With 2 steps the correlation with exact patching is 0.73, down from 0.86 with 10.

Two points on the path are a rough estimate of an average gradient that changes along it, so the scores are noisier. They
are still clearly related to the exact effects: the full gradient is not needed to rank nodes, but the integral needs
more than a couple of steps to be accurate.
</details>

<details>
<summary>Reveal Q5</summary>

**c, 0.6 to 0.7** (3 points). Removing those five features gives a worst-group accuracy of 0.672,
against 0.688 with all ten and 0.584 with none.

If you chose a lower interval, you might have expected half as many features to give half the gain. These five
recover $(0.672 - 0.584)/(0.688 - 0.584)$, about 85% of the gain. Would the other five do as well on their own?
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
# ! TAGS: []

EDGES_Q1 = [0.3, 0.7, 1.5, 3.0]
EDGES_Q2 = [100, 250, 500, 1000]
EDGES_Q3 = [0.4, 0.6, 0.8, 0.9]
EDGES_Q4 = [0.5, 0.8, 0.9, 0.97]
EDGES_Q5 = [0.5, 0.6, 0.7, 0.8]


def letter(value: float, edges: list[float]) -> str:
    """The interval (a to e) that `value` falls in, given four increasing edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


if MAIN:
    # Q1: a gentler readout.
    exact_1 = exact_edge_patch_scores(
        utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, lambda r: utils.toy_metric(r, 1.0)
    )
    eap_1 = edge_scores_ig(
        utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, lambda r: utils.toy_metric(r, 1.0), steps=1
    )
    q1 = (eap_1 - exact_1).abs().max().item()

    # Q2: doubled threshold.
    q2 = sum(int(m.sum()) for m in threshold_feature_graph(feature_scores, error_scores, 2 * TAU)[0])

    # Q3: the same graph on relative-clause prompts.
    rel_clean, rel_corrupt, _, _ = utils.agreement_prompts(model, "rel", n=150)
    rel_runner = GraphRunner(model, saes, rel_clean.to(device), rel_corrupt.to(device), metric_fn)
    q3 = rel_runner.faithfulness([m.to(device) for m in graph_masks], all_err)

    # Q4: two integration steps, against exact patching over the same nodes.
    scores_2, _ = ig_node_scores(
        model, saes, clean_tokens[check_prompts], corrupt_tokens[check_prompts], metric_fn, steps=2
    )
    estimates_2 = t.stack([scores_2[layer][position, feature] for layer, position, feature in nodes_checked]).cpu()
    q4 = np.corrcoef(estimates_2.numpy(), exact_effects.cpu().numpy())[0, 1]

    # Q5 uses the first five IDs from the worked example, independent of your Part 3 choices.
    q5 = shift_eval([600, 19874, 23063, 18206, 17209])["worst_group_accuracy"]

    print(f"Q1: EAP error at kappa=1 {q1:.3f}   Q2: nodes at 2*tau {q2}   Q3: relative-clause faithfulness {q3:.3f}")
    print(f"Q4: Pearson with 2 steps {q4:.3f}   Q5: worst-group accuracy with 5 features {q5:.3f}")
    assert letter(q1, EDGES_Q1) == quiz.questions["Q1"].key
    assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key
    assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key
    assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key
    assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key
    print("The written key matches these runs.")

    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    names = ["Q1: EAP error", "Q3: faithfulness", "Q4: Pearson", "Q5: worst-group accuracy"]
    values = [q1, q3, q4, q5]
    ax.barh(names[::-1], values[::-1], color="#2a6f97")
    ax.set(xlim=(0, 1), title="The quiz runs")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="800">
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
## Anomaly hunt: the readout scale

In Part 1 the EAP error depended on how saturated the readout was. Sweep $\kappa$ from 0.1 to 10 and plot EAP's and
IG's largest error against it. Predict the shape before you plot: does the error grow forever with $\kappa$? Where
does it peak, and what happens to IG with 32 steps at very large $\kappa$, where the readout is nearly a step function?

## Reproduce the paper's setting

Marks et al. run Pythia-70M with their own dictionaries for attention outputs, MLP outputs and the residual stream,
and find edges between nodes as well. Loading those dictionaries is a multi-gigabyte download. As an open exercise,
swap this lesson's residual SAEs for theirs, add the edge attribution between adjacent layers' nodes, and ask whether
the feature graph for agreement stays as small.

## What this lesson doesn't show

- **Residual-stream dictionaries only.** The paper also uses attention-output and MLP-output SAEs, so its nodes are the
  updates each component writes. Ours are the whole residual at each layer, which is why every layer's scores add up
  to the same total.
- **Skip-path edges only, for one position.** The edges you score run along the skip connection between adjacent
  layers. They leave out what each layer's attention and MLP add, and we only look at the subject token. The paper's
  graphs have complete edges between nodes.
- **One task and one slice of one dataset.** Agreement across a prepositional phrase with 30 nouns, and professor
  against nurse, are narrow. The SHIFT improvement could look different for other professions or other layers.
- **Counterfactual ablation.** A node outside the graph is pinned to the corrupt run's value, not to a mean over many
  inputs. The two can disagree.
- **Different readers will choose different features.** Comparing lists of different lengths mixes the effect of
  reading the examples with the number of features removed.

## Further reading

- [Marks et al., Sparse Feature Circuits](https://arxiv.org/abs/2403.19647): the method, the agreement circuits and SHIFT.
- [Bloom, GPT-2 Small residual-stream SAEs](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted): the dictionaries
  used here.
- [De-Arteaga et al., Bias in Bios](https://arxiv.org/abs/1901.09451): the dataset.
'''
