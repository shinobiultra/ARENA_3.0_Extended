# %%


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

# %%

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

# %%

def exact_edge_ablation_effects(circuit: PlantedCircuit) -> t.Tensor:
    """Metric drop from removing each edge on its own: effects[s, d] = metric(all) - metric(all but s->d)."""
    full = float(planted_metric(circuit))
    effects = t.zeros_like(circuit.weights)
    for s, d in edge_list(circuit):
        mask = t.ones_like(circuit.weights)
        mask[s, d] = 0.0
        effects[s, d] = full - float(planted_metric(circuit, edge_mask=mask))
    return effects


def integrated_edge_attribution_scores(circuit: PlantedCircuit, ig_steps: int = 16) -> t.Tensor:
    """Edge-gate integrated gradients with the midpoint rule over `ig_steps` steps."""
    active = (circuit.weights != 0).float()
    scores = t.zeros_like(circuit.weights)
    for k in range(ig_steps):
        gates = (active * (k + 0.5) / ig_steps).requires_grad_(True)
        (grad,) = t.autograd.grad(planted_metric(circuit, edge_mask=gates), gates)
        scores += grad * active
    return scores / ig_steps


if MAIN:
    tests.test_exact_edge_ablation_effects(exact_edge_ablation_effects, make_planted_circuit)
    tests.test_integrated_edge_attribution_scores(integrated_edge_attribution_scores, make_planted_circuit)

# %%

if MAIN:
    exact = exact_edge_ablation_effects(circuit)
    ig = integrated_edge_attribution_scores(circuit)
    print(f"{'edge':<52} {'exact':>7} {'IG':>7}")
    for s, d in edge_list(circuit):
        print(f"{circuit.node_names[s] + ' -> ' + circuit.node_names[d]:<52} {exact[s, d]:7.3f} {ig[s, d]:7.3f}")
    print(f"sum over edges: exact {exact.sum():.3f}, IG {ig.sum():.3f}, metric {float(planted_metric(circuit)):.3f}")
    fig = utils.plot_planted_scores(circuit, exact, ig)
    plt.show()

# %%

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

# %%

def minimality(circuit: PlantedCircuit, edges: Sequence[tuple[int, int]]) -> float:
    """Smallest fraction of the clean-corrupt gap lost by removing one edge from the circuit."""
    clean, corrupt = float(planted_metric(circuit)), float(planted_metric(circuit, inputs=circuit.corrupt_inputs))
    kept = float(planted_metric(circuit, edge_mask=circuit_mask(circuit, edges)))
    drops = []
    for edge in edges:
        rest = [e for e in edges if e != edge]
        drops.append(kept - float(planted_metric(circuit, edge_mask=circuit_mask(circuit, rest))))
    return min(drops) / (clean - corrupt)


if MAIN:
    tests.test_minimality(minimality, faithfulness, make_planted_circuit)

# %%

if MAIN:
    padded = [*path_edges, (0, 4)]
    for name, edges in [("top path", path_edges), ("top path + France -> syntax-router", padded)]:
        print(f"{name:<36} faithfulness {faithfulness(circuit, edges):.3f}   minimality {minimality(circuit, edges):.3f}")

# %%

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

# %%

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

# %%

def node_influence(graph: Graph) -> t.Tensor:
    """Total influence of each column node on the metric, on the abs-normalised graph."""
    A = graph.adjacency.abs()
    A = A / A.sum(dim=1, keepdim=True).clamp_min(1e-12)
    n = graph.n_feat
    step = A[-1].clone()
    total = step.clone()
    for _ in range(graph.n_layers + 1):
        step = step[:n] @ A[:n]
        total += step
    return total


def prune_graph(graph: Graph, node_frac: float = 0.8) -> t.Tensor:
    """Indices of the most influential features, covering `node_frac` of the total feature influence."""
    influence = node_influence(graph)[: graph.n_feat]
    order = influence.argsort(descending=True)
    cumulative = influence[order].cumsum(0) / influence.sum()
    n_keep = int((cumulative < node_frac).sum()) + 1
    return order[:n_keep].sort().values


if MAIN:
    tests.test_node_influence(node_influence, Graph)
    tests.test_prune_graph(prune_graph, Graph)

# %%

def error_node_share(graph: Graph, keep: t.Tensor) -> float:
    """Error nodes' share of the influence on error nodes, embeddings and the kept features."""
    influence = node_influence(graph)
    n, n_err = graph.n_feat, graph.n_err
    error = influence[n : n + n_err].sum()
    embeddings = influence[n + n_err :].sum()
    return float(error / (error + influence[keep].sum() + embeddings))


def group_supernodes(graph: Graph, keep: t.Tensor) -> dict[tuple[int, int], list[int]]:
    """Kept features grouped by (layer, position), keys sorted."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i in keep.tolist():
        groups.setdefault((int(graph.feat_layer[i]), int(graph.feat_pos[i])), []).append(i)
    return dict(sorted(groups.items()))


if MAIN:
    tests.test_error_node_share(error_node_share, Graph)
    tests.test_group_supernodes(group_supernodes, Graph)

# %%

if MAIN:
    if RUN_GPT2:
        gt_keep = prune_graph(gt_graph, 0.8)
        gt_groups = group_supernodes(gt_graph, gt_keep)
        print(f"kept {len(gt_keep)} of {gt_graph.n_feat} features in {len(gt_groups)} supernodes")
        print(f"error-node share: {error_node_share(gt_graph, gt_keep):.3f}")
        by_layer = t.bincount(gt_graph.feat_layer[gt_keep], minlength=12).tolist()
        print("kept features per layer:", by_layer)

# %%

def predicted_effect(graph: Graph, keep: t.Tensor, remove: Sequence[int], propagate: bool = True) -> float:
    """Linear-graph prediction of the metric change when the features `remove` are zeroed."""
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


if MAIN:
    tests.test_predicted_effect(predicted_effect, Graph)

# %%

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

# %%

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

# %%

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

# %%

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

# %%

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

# %%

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

# %%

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

# %%

if MAIN:
    if RUN_GPT2:
        rep = reports["greater-than (1732 -> 17__)"]
        effects = {k: (p, m) for k, p, m in zip(rep["keys"], rep["predicted"], rep["measured"])}
        viewer = utils.graph_viewer(gt_graph, gt_groups, effects)
        viewer.show()

# %%
