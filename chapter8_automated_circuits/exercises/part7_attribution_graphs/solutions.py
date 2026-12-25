# %%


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

# %%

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

# %%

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

# %%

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

# %%

def kept_by_layer(keys: list[tuple[int, int]], predicted: t.Tensor, measured: t.Tensor) -> dict[int, float]:
    """For every layer that has supernodes: the slope of measured on predicted effect over that layer's supernodes."""
    layers = t.tensor([layer for layer, _ in keys])
    return {layer: slope(predicted[layers == layer], measured[layers == layer]) for layer in layers.unique().tolist()}


def plot_kept_by_layer(ax, keys: list[tuple[int, int]], predicted: t.Tensor, measured: t.Tensor) -> None:
    """Measured / predicted against the layer: a dot per supernode, and a bar at each layer's slope."""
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


if MAIN:
    tests.test_kept_by_layer(kept_by_layer)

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

# %%

def put_back(
    model, transcoders, graph: Graph, sets: list[list[int]], predicted: t.Tensor, metric_fn: Callable,
    order: Sequence[int], dose: float = 0.02,
) -> list[float]:
    """Slope of `sets` in the replacement model, then with GPT-2's own MLPs back at order[:1], order[:2], ..."""
    slopes = []
    for k in range(len(order) + 1):
        stand_ins = [layer for layer in range(graph.n_layers) if layer not in order[:k]]
        with model.hooks(fwd_hooks=replacement_hooks(model, transcoders, graph, stand_ins)):
            effect = real_effect(model, transcoders, graph, sets, metric_fn, (ATTENTION, LAYERNORM), dose).cpu() / dose
        slopes.append(slope(predicted, effect))
    return slopes


if MAIN:
    tests.test_put_back(put_back, replacement_hooks, Graph, Transcoder)

# %%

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

# %%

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

# %%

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

# %%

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

# %%

if MAIN:
    if RUN_GPT2:
        res = results["greater-than (1732 -> 17__)"]
        effects = {k: (float(p), float(m)) for k, p, m in zip(res["keys"], res["predicted"], res["free"])}
        viewer = utils.graph_viewer(gt_graph, gt_groups, effects)
        viewer.show()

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
