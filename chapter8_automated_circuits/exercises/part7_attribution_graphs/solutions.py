# %%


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
        leaves = node_influence(gt_graph)[gt_graph.n_feat :]  # error nodes, then embeddings
        print(f"error nodes' share of the leaves alone: {leaves[: gt_graph.n_err].sum() / leaves.sum():.3f}")
        by_layer = t.bincount(gt_graph.feat_layer[gt_keep], minlength=12).tolist()
        print("kept features per layer:", by_layer)

# %%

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

# %%

def predicted_effect(
    graph: Graph, keep: t.Tensor, remove: Sequence[int], propagate: bool = True, floor: bool = False
) -> float:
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
                if floor:
                    r[idx] = r[idx].clamp_min(-1.0)
    return float(A[-1, :n] @ r)


if MAIN:
    tests.test_predicted_effect(predicted_effect, Graph)

# %%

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


if MAIN:
    tests.test_real_effect(real_effect, Graph, Transcoder)

# %%

ATTENTION, LAYERNORM = "hook_pattern", "hook_scale"

if MAIN:
    if RUN_GPT2:
        year_pos, last_pos = 8, gt_graph.n_pos - 1
        for key in [(0, year_pos), (8, last_pos)]:
            features = gt_groups[key]
            effect = real_effect(gpt2, transcoders, gt_graph, [features], greater_than_metric).item()
            print(f"layer {key[0]} on {gt_graph.token_strs[key[1]]!r} ({len(features)} features): "
                  f"graph says {predicted_effect(gt_graph, gt_keep, features):+.2f}, GPT-2 says {effect:+.2f}")

# %%

def matched_control(graph: Graph, groups: dict[tuple[int, int], list[int]]) -> dict[tuple[int, int], list[int] | None]:
    """For each supernode, the same number of other features at its site, as close in activation as are available."""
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


if MAIN:
    tests.test_matched_control(matched_control, Graph)

# %%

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

# %%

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
    n = len(predicted)
    idx = t.randint(n, (n_boot, n), generator=t.Generator().manual_seed(seed))
    shift = pearson(predicted[idx], frozen[idx]) - pearson(predicted[idx], free[idx])
    lo, hi = t.quantile(shift, t.tensor([0.025, 0.975])).tolist()
    return float(pearson(predicted, free)), float(pearson(predicted, frozen)), (lo, hi)


if MAIN:
    tests.test_agreement_shift(agreement_shift)

# %%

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

# %%

def leave_one_layer_out(keys: list[tuple[int, int]], predicted: t.Tensor, measured: t.Tensor) -> dict[int, float]:
    """r(predicted, measured) without one layer's supernodes, for every layer that has any."""
    layers = t.tensor([layer for layer, _ in keys])
    return {
        layer: float(pearson(predicted[layers != layer], measured[layers != layer])) for layer in layers.unique().tolist()
    }


if MAIN:
    tests.test_leave_one_layer_out(leave_one_layer_out)

# %%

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

# %%

if MAIN:
    if RUN_GPT2:
        for name, res in tested.items():
            pred, above_0 = res["predicted"], res["above_0"]
            res["r_free_above_0"], res["r_frozen_above_0"] = (float(pearson(pred[above_0], res[k][above_0])) for k in ["free", "frozen"])
            print(f"{res['task']:<14}{name:<14} all: {res['r_free']:+.2f} -> {res['r_frozen']:+.2f}    "
                  f"without layer 0: {res['r_free_above_0']:+.2f} -> {res['r_frozen_above_0']:+.2f}")
        fig = utils.plot_prompt_shifts(tested, without_layer_0=True)
        plt.show()

# %%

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

# %%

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

# %%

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

# %%

if MAIN:
    if RUN_GPT2:
        for name, runs in answers.items():
            both, ln, attention, nothing = (runs[f"GPT-2, {world}"] for world in WORLDS)
            added_up = ln + attention - both
            print(f"{name}: added up {added_up:+.2f}, measured {nothing:+.2f}, interaction {nothing - added_up:+.2f}")

# %%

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

# %%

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

# %%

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

# %%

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

# %%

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
        greater_than, yen = tasks
        gt, world = results[greater_than], own_world[greater_than]
        in_gpt2, predicted, above_0 = world["GPT-2, dose 2%"], world["predicted"], world["above_0"]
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

# %%

if MAIN:
    if RUN_GPT2:
        res = results["greater-than (1732 -> 17__)"]
        effects = {k: (float(p), float(m)) for k, p, m in zip(res["keys"], res["predicted"], res["free"])}
        viewer = utils.graph_viewer(gt_graph, gt_groups, effects)
        viewer.show()

# %%
