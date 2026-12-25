"""Loading and plotting helpers for [8.7] Circuit Tracing with Attribution Graphs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
RELEASED_TRANSCODERS = ("jacobdunefsky/gpt2small-transcoders", "8f254a3a8cda641cb078137415b6b9503e10fc6b")


@dataclass(frozen=True)
class Transcoder:
    """A released ReLU transcoder for one MLP: `W_enc (d_model, features)`, `b_enc`, `W_dec (features, d_model)`, `b_dec`."""

    W_enc: t.Tensor
    b_enc: t.Tensor
    W_dec: t.Tensor
    b_dec: t.Tensor


def load_gpt2(device: str):
    """GPT-2 Small as a HookedTransformer, pinned to one Hugging Face revision."""
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_model = AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION)
    tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
    model = HookedTransformer.from_pretrained("gpt2-small", hf_model=hf_model, tokenizer=tokenizer, device=device)
    model.requires_grad_(False)  # we differentiate with respect to features, never weights: this makes graphs much faster
    return model


def load_transcoders(device: str, n_layers: int = 12) -> list[Transcoder]:
    """Download all of GPT-2 Small's released MLP transcoders (Dunefsky et al., about 150 MB a layer)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    repo, revision = RELEASED_TRANSCODERS
    transcoders = []
    for layer in range(n_layers):
        path = hf_hub_download(repo, f"gpt2-small-dun-chl-mlp-tc{layer}/sae.safetensors", revision=revision)
        w = load_file(path, device=device)
        transcoders.append(Transcoder(w["W_enc"], w["b_enc"], w["W_dec"], w["b_dec"]))
    return transcoders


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


def edge_list(circuit: PlantedCircuit) -> list[tuple[int, int]]:
    return [(int(s), int(d)) for s, d in zip(*t.where(circuit.weights != 0))]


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
    model, transcoders: list[Transcoder], tokens: t.Tensor, metric_fn: Callable, batch_size: int = 128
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


def plot_planted_scores(circuit, exact: t.Tensor, ig: t.Tensor):
    """Exact single-edge ablation effect against edge-gate IG score, one point per edge of the planted graph."""
    on_path = set(zip(circuit.ground_truth_path[:-1], circuit.ground_truth_path[1:]))
    fig, ax = plt.subplots(figsize=(6.6, 4.8), constrained_layout=True)
    names = circuit.node_names
    clusters: dict[tuple[float, float], list[tuple[str, bool]]] = {}
    for s, d in zip(*t.where(circuit.weights != 0)):
        pair = (names[s], names[d])
        x, y = float(ig[s, d]), float(exact[s, d])
        ax.scatter(x, y, s=60, color="#c1121f" if pair in on_path else "#8d99ae", zorder=3)
        key = (round(x / 0.03) * 0.03, round(y / 0.06) * 0.06)
        clusters.setdefault(key, []).append((f"{names[s].split(':')[1]} -> {names[d].split(':')[1]}", pair in on_path))
    for (x, y), members in clusters.items():
        label = "\n".join(m for m, _ in members) if len(members) <= 2 else f"{len(members)} distractor edges"
        ax.annotate(label, (x, y), fontsize=7.5, xytext=(8, -4), textcoords="offset points", va="top")
    top = float(max(exact.max(), ig.max())) * 1.1
    ax.plot([0, top], [0, top], color="black", lw=0.8, ls="--", label="IG score = exact effect")
    ax.scatter([], [], color="#c1121f", label="edge on the planted path")
    ax.scatter([], [], color="#8d99ae", label="distractor edge")
    ax.set(xlabel="edge-gate IG score", ylabel="exact effect of removing the edge", title="Two ways to score an edge")
    ax.legend(fontsize=8, loc="center right")
    return fig


BLUE, ORANGE, GREY, INK = "#2a6f97", "#d9730d", "#adb5bd", "#343a40"


def _interval_of_mean(x: np.ndarray, n_boot: int = 4000) -> tuple[float, float]:
    """95% bootstrap interval of a mean."""
    idx = np.random.default_rng(0).integers(len(x), size=(n_boot, len(x)))
    return tuple(np.quantile(x[idx].mean(1), [0.025, 0.975]))


def _diagonal(ax, lo: float, hi: float) -> None:
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.9, ls="--", zorder=1, label="measured = predicted")
    ax.axhline(0, color="#dee2e6", lw=0.8, zorder=0)
    ax.axvline(0, color="#dee2e6", lw=0.8, zorder=0)


def plot_control_ladder(ladders: dict[str, dict[str, t.Tensor]]):
    """Mean |metric change| of supernodes and of each control, with 95% bootstrap intervals over supernodes."""
    fig, axes = plt.subplots(1, len(ladders), figsize=(5.8 * len(ladders), 3.6), constrained_layout=True, sharey=True)
    for ax, (name, ladder) in zip(np.atleast_1d(axes), ladders.items()):
        labels = list(ladder)
        for row, label in enumerate(labels):
            x = ladder[label].numpy()
            lo, hi = _interval_of_mean(x)
            ax.barh(row, x.mean(), color=BLUE if row == 0 else GREY, height=0.62)
            ax.plot([lo, hi], [row, row], color=INK, lw=1.6)
            ax.text(hi + 0.006, row, f"{x.mean():.3f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(labels)), labels)
        ax.set(title=f"{name}\n{len(ladder[labels[0]])} supernodes with a control at their site", xlabel="mean |change in metric| in GPT-2")
        ax.margins(x=0.14)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].invert_yaxis()
    fig.suptitle("Supernodes against ever stricter controls (bars: mean, lines: 95% interval)")
    return fig


def plot_leave_one_layer_out(results: dict[str, dict], left_out: dict[str, dict[str, dict[int, float]]]):
    """Top: r(predicted, measured) with one layer's supernodes left out at a time. Bottom: the points behind it."""
    fig, axes = plt.subplots(2, len(results), figsize=(6.2 * len(results), 8.0), constrained_layout=True, squeeze=False)
    for column, (name, res) in enumerate(results.items()):
        ax, runs = axes[0, column], left_out[name]
        for kind, colour in [("free", INK), ("frozen", BLUE)]:
            ax.axhline(res[f"r_{kind}"], color=colour, lw=1, ls=":", zorder=0)
        for layer in runs["free"]:
            pair = runs["free"][layer], runs["frozen"][layer]
            ax.plot([layer, layer], pair, color=ORANGE if layer == 0 else GREY, lw=2, zorder=1)
            ax.scatter(layer, pair[1], s=62, color=BLUE, zorder=2, label="attention frozen" if layer == 0 else None)
            ax.scatter(layer, pair[0], s=62, facecolors="white", edgecolors=INK, lw=1.6, zorder=3,
                       label="attention free" if layer == 0 else None)
        ax.set(xticks=range(12), xlabel="layer left out", ylim=(-0.5, 1), ylabel="r(predicted, measured) over the rest",
               title=f"{name}\ndotted lines: all {len(res['predicted'])} supernodes")
        ax.legend(fontsize=8.5, loc="lower right", frameon=False)

        ax = axes[1, column]
        first = np.array([layer == 0 for layer, _ in res["keys"]])
        pred, frozen = res["predicted"].numpy(), res["frozen"].numpy()
        x = np.array([pred.min(), pred.max()])
        ax.scatter(pred[~first], frozen[~first], s=26, color=GREY, zorder=2, label="layers 1 to 11")
        ax.scatter(pred[first], frozen[first], s=46, color=ORANGE, zorder=3, label="layer 0")
        for i in np.argsort(-np.abs(pred) * first)[:2]:
            pos = res["keys"][i][1]
            ax.annotate(f"{res['token_strs'][pos]!r} (pos {pos})", (pred[i], frozen[i]), xytext=(7, 5), textcoords="offset points",
                        fontsize=8.5, color=INK)
        for mask, colour, label in [(first | ~first, ORANGE, "line through all of them"), (~first, INK, "without layer 0")]:
            a, b = np.polyfit(pred[mask], frozen[mask], 1)
            reach = x if mask.all() else np.array([pred[mask].min(), pred[mask].max()])
            ax.plot(reach, a * reach + b, color=colour, lw=1.8, zorder=1, label=label)
        ax.set(xlabel="the graph's prediction", ylabel="GPT-2, attention frozen")
        ax.legend(fontsize=8.5, frameon=False)
    for ax in axes.flat:
        ax.axhline(0, color="#dee2e6", lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_supernode_graph(graph, groups: dict, influence: t.Tensor, labels: dict, year_push: dict, first_year: int, n_edges: int = 40):
    """Left: supernodes at (token, layer), sized by influence, with the edges that carry most credit and the tokens the
    labelled ones push up. Right: how far each supernode on the last token pushes each year."""
    fig, (ax, right) = plt.subplots(1, 2, figsize=(16, 7.2), constrained_layout=True, width_ratios=[2.1, 1])
    n, names = graph.n_feat, list(groups)
    A = graph.adjacency.abs()
    credit = influence[:n, None] * (A / A.sum(1, keepdim=True).clamp_min(1e-12))[:n, :n]
    group_of = t.full((n,), len(names), dtype=t.long, device=credit.device)
    for g, key in enumerate(names):
        group_of[t.as_tensor(groups[key], device=credit.device)] = g
    flow = t.zeros(len(names) + 1, n, device=credit.device).index_add_(0, group_of, credit)
    flow = t.zeros(len(names) + 1, len(names) + 1, device=credit.device).index_add_(1, group_of, flow)[:-1, :-1].cpu()
    top = flow.flatten().topk(n_edges).indices.tolist()
    for i in top:
        target, source = names[i // len(names)], names[i % len(names)]
        ax.plot([source[1], target[1]], [source[0], target[0]], color=GREY, zorder=1, solid_capstyle="round",
                lw=0.6 + 7 * float((flow.flatten()[i] / flow.max()) ** 0.5), alpha=0.55)
    size = np.array([float(influence[groups[key]].sum()) for key in names])
    ax.scatter([pos for _, pos in names], [layer for layer, _ in names], s=2600 * size / size.max(), zorder=2,
               color=[BLUE if key in labels else "#a5c4d8" for key in names], edgecolors="white", lw=1)
    last = graph.n_pos - 1
    for (layer, pos), tokens in labels.items():
        text = " ".join(token.strip() for token in tokens[: 5 if pos == last else 2])
        ax.annotate(text.replace("$", r"\$"), (pos, layer), xytext=(17, 0) if pos == last else (9, 13 if pos % 2 else -17),
                    textcoords="offset points", va="center", fontsize=9, color=INK, zorder=3,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8))
    ax.set_xticks(range(1, graph.n_pos), [repr(token) for token in graph.token_strs[1:]], rotation=35, ha="right")
    ax.set(yticks=range(graph.n_layers), ylabel="layer", xlim=(0.4, last + 2.4), ylim=(-0.9, graph.n_layers - 0.3),
           title="Supernodes of the pruned graph: size = influence, lines = strongest credit, text = tokens pushed up")
    ax.spines[["top", "right"]].set_visible(False)
    shades = plt.get_cmap("viridis")(np.linspace(0.05, 0.85, len(year_push)))
    for (layer, push), colour in zip(sorted(year_push.items()), shades):
        right.plot(range(100), push.numpy(), lw=1.8, color=colour, label=f"layer {layer}")
    right.axvline(first_year + 0.5, color=ORANGE, lw=1.6, ls="--", label=f"after {first_year}")
    right.axhline(0, color="#dee2e6", lw=0.8, zorder=0)
    right.set(xlabel="year token, 00 to 99", ylabel="push on its logit (mean over years removed)",
              title=f"What the supernodes on the last {graph.token_strs[-1]!r} write")
    right.legend(fontsize=9, frameon=False)
    right.spines[["top", "right"]].set_visible(False)
    return fig


def _end_labels(ax, x: float, values: dict[str, float], gap: float, reach: float, colours: dict[str, str] | None = None) -> None:
    """Write each line's name to the right of its last point, pushed apart until none overlap."""
    labels = sorted((value, name) for name, value in values.items())
    y = [value for value, _ in labels]
    for _ in range(300):
        for i in range(len(y) - 1):
            overlap = gap - (y[i + 1] - y[i])
            if overlap > 0:
                y[i], y[i + 1] = y[i] - overlap / 2, y[i + 1] + overlap / 2
    for height, (value, name) in zip(y, labels):
        ax.plot([x + 0.1 * reach, x + reach], [value, height], color=GREY, lw=0.7, zorder=0)
        ax.text(x + 1.2 * reach, height, name, va="center", fontsize=8.5, color=(colours or {}).get(name, INK))


def plot_prompt_shifts(tested: dict[str, dict]):
    """r(predicted, measured) with attention free and frozen, one line per prompt, one panel per task."""
    tasks = list(dict.fromkeys(res["task"] for res in tested.values()))
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks) + 0.8, 4.4), constrained_layout=True, sharey=True)
    for ax, task, colour in zip(np.atleast_1d(axes), tasks, [ORANGE, BLUE]):
        pairs = {name: (res["r_free"], res["r_frozen"]) for name, res in tested.items() if res["task"] == task}
        for pair in pairs.values():
            ax.plot([0, 1], pair, "o-", color=colour, lw=1.8, ms=6, alpha=0.8)
        _end_labels(ax, 1, {name: pair[1] for name, pair in pairs.items()}, gap=0.075, reach=0.08)
        mean = np.array(list(pairs.values())).mean(0)
        ax.plot([0, 1], mean, "s-", color=INK, lw=3, ms=8, label=f"mean: {mean[0]:.2f} to {mean[1]:.2f}")
        ax.axhline(0, color="#dee2e6", lw=0.8, zorder=0)
        ax.set_xticks([0, 1], ["attention\nfree", "attention\nfrozen"])
        ax.set(title=task, xlim=(-0.15, 1.6), ylim=(-0.4, 1.08))
        ax.legend(fontsize=8.5, loc="lower left", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("r(predicted, measured in GPT-2)")
    return fig


def plot_own_world(own_world: dict[str, dict]):
    """Predicted against measured effect per unit dose, in the replacement model and in GPT-2, everything frozen."""
    fig, axes = plt.subplots(1, len(own_world), figsize=(6.6 * len(own_world), 6.0), constrained_layout=True)
    for ax, (name, runs) in zip(np.atleast_1d(axes), own_world.items()):
        pred = runs["predicted"].numpy()
        stand_in, real = (runs[f"{model}, dose 2%"].numpy() for model in ["replacement model", "GPT-2"])
        everything = np.concatenate([pred, stand_in, real])
        pad = 0.06 * np.ptp(everything)
        lo, hi = everything.min() - pad, everything.max() + pad
        _diagonal(ax, lo, hi)
        ax.vlines(pred, stand_in, real, color=GREY, lw=1, alpha=0.7, zorder=1)
        ax.scatter(pred, stand_in, s=42, marker="s", color=GREY, zorder=2, label="replacement model")
        ax.scatter(pred, real, s=40, color=BLUE, alpha=0.85, zorder=3, label="GPT-2")
        for i in np.argsort(-np.abs(pred))[:2]:
            pos = runs["keys"][i][1]
            last = "last " if pos == len(runs["token_strs"]) - 1 else ""
            ax.annotate(f"{last}{runs['token_strs'][pos]!r}", (pred[i], real[i]), xytext=(0, 9), textcoords="offset points",
                        fontsize=10, ha="center", color=INK)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="change in metric the graph predicts",
               ylabel="measured change / dose", title=name)
        ax.legend(fontsize=9, loc="lower right")
    fig.suptitle("The same 2% step in two models, attention and LayerNorm frozen")
    return fig


def plot_put_back(swaps: dict[str, dict[str, list[float]]]):
    """Top: slope of the layer-0 supernodes while GPT-2's own MLPs come back in two orders. Bottom: each MLP on its own."""
    fig, axes = plt.subplots(2, len(swaps), figsize=(6.4 * len(swaps), 7.2), constrained_layout=True, squeeze=False,
                             height_ratios=[1.6, 1], sharey="row")
    for column, (name, runs) in enumerate(swaps.items()):
        ax = axes[0, column]
        for (label, slopes), colour, first in zip([(k, v) for k, v in runs.items() if k != "alone"], [BLUE, ORANGE], [5, 0]):
            ax.plot(range(len(slopes)), slopes, "o-", color=colour, lw=1.8, ms=6, label=label)
            ax.plot(range(first, first + 7), slopes[first : first + 7], color=colour, lw=7, alpha=0.25, solid_capstyle="round")
        ax.axhline(0, color="#dee2e6", lw=0.8, zorder=0)
        ax.set(xticks=range(12), xlabel="number of layers with GPT-2's own MLP", title=f"{name}\nwide bands: MLPs 6 to 11 come back")
        ax.legend(frameon=False, title="order", fontsize=9)
        ax = axes[1, column]
        ax.bar(range(1, 12), runs["alone"], color=GREY, width=0.65)
        for layer, value in enumerate(runs["alone"], start=1):
            ax.text(layer, value + 0.02, f"{value:.2f}", ha="center", fontsize=8.5, color=INK)
        ax.axhline(1, color=INK, lw=0.9, ls="--")
        ax.set(xticks=range(1, 12), xlabel="the only layer with GPT-2's own MLP")
    for ax in axes[:, 0]:
        ax.set_ylabel("slope: measured / predicted")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Layer-0 supernodes, 2% step, everything frozen")
    return fig


def plot_entry(entries: dict[str, list[float]], by_prompt: dict[str, list[float]], task_of: dict[str, str]):
    """GPT-2's effect over the replacement model's when one fixed write enters at each layer."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True, sharey=True, width_ratios=[1, 1.15])
    for (label, kept), colour, home in zip(entries.items(), [ORANGE, BLUE], [0, 8]):
        axes[0].plot(range(len(kept)), kept, "o-", color=colour, lw=2.2, ms=7, label=label)
        axes[0].scatter(home, kept[home], s=260, facecolors="none", edgecolors=colour, lw=2, zorder=4)
    axes[0].set(title="two writes on the 1732 prompt (ring: the layer it comes from)", ylabel="GPT-2's effect / the replacement model's")
    axes[0].legend(frameon=False, loc="upper left")
    palette = dict(zip(dict.fromkeys(task_of.values()), [ORANGE, BLUE]))
    for name, kept in by_prompt.items():
        axes[1].plot(range(len(kept)), kept, "o-", color=palette[task_of[name]], lw=1.6, ms=4, alpha=0.75)
    _end_labels(axes[1], len(kept) - 1, {name: kept[-1] for name, kept in by_prompt.items()}, gap=0.075, reach=0.35,
                colours={name: palette[task] for name, task in task_of.items()})
    axes[1].set(title="the layer-0 write on each prompt's year or city", xlim=(-0.4, len(kept) + 0.9))
    for ax in axes:
        ax.axhline(1, color=INK, lw=0.9, ls="--")
        ax.axhline(0, color="#dee2e6", lw=0.8, zorder=0)
        ax.set(xticks=range(9), xlabel="layer the write enters at")
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_answers(answers: dict[str, dict[str, float]]):
    """What each model says about removing one supernode, from the graph to GPT-2 as it is."""
    fig, axes = plt.subplots(1, len(answers), figsize=(7.2 * len(answers), 4.6), constrained_layout=True, sharey=True)
    for ax, (name, runs) in zip(np.atleast_1d(axes), answers.items()):
        values = list(runs.values())
        colours = [INK, INK, GREY, BLUE, BLUE, BLUE, ORANGE]
        ax.bar(range(len(values)), values, color=colours, width=0.68)
        for x, value in enumerate(values):
            ax.text(x, value + (0.1 if value >= 0 else -0.1), f"{value:+.2f}", ha="center", fontsize=10,
                    va="bottom" if value >= 0 else "top", color=INK)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(len(values)), [label.replace(" with ", "\nwith ").replace(", ", ",\n").replace(" model", "\nmodel")
                                           .replace(" frozen", "\nfrozen") for label in runs], fontsize=9)
        ax.set(title=name, ylabel="change in metric when it is removed")
        ax.margins(y=0.14)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_quiz_runs(runs: dict[str, float], gt: dict, world: dict, smaller: t.Tensor, q2: list[float], half: dict[str, float], q6: dict[str, float]):
    """The quiz's key runs on GPT-2 in one row (Q2 to Q6)."""
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2), constrained_layout=True)
    axes[0].bar(["transcoders\neverywhere", "MLPs 9-11\nback", "MLPs 1-8\nback"], q2, color=[GREY, BLUE, GREY], width=0.6)
    axes[0].set(title="Q2: slope of the layer-8 supernodes")
    last = gt["keys"].index((11, max(pos for _, pos in gt["keys"])))
    values = [float(gt["free"][last]), runs["Q3"], float(gt["predicted"][last])]
    axes[1].bar(["all free", "LayerNorm\nfrozen", "graph"], values, color=[GREY, BLUE, INK], width=0.6)
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[1].set(title="Q3: layer 11 on the last ' 17'", ylabel="change in metric")
    axes[2].scatter(world["GPT-2, dose 2%"].numpy(), smaller.numpy(), s=22, color=BLUE)
    axes[2].axline((0, 0), slope=1, color=INK, lw=0.9, ls="--")
    axes[2].set(title=f"Q4: slope on the graph is still {runs['Q4']:.2f}", xlabel="GPT-2's effect / dose, dose 2%", ylabel="the same, dose 0.2%")
    axes[3].bar(list(half), list(half.values()), color=[GREY, BLUE, GREY], width=0.6)
    axes[3].set(title="Q5: the last ' 17' in the replacement model", xlabel="dose", ylabel="effect / dose / prediction")
    axes[4].bar(["B: L4 write\nat layer 0", "D: L1 write\nat layer 4", "A: L4 write\nat layer 5", "C: L1 write\nat layer 8"],
                [q6[k] for k in "BDAC"], color=BLUE, width=0.6)
    axes[4].set(title="Q6: GPT-2 / replacement model")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def graph_viewer(graph, groups, effects: dict | None = None, top_edges: int = 60):
    """A Plotly view of a pruned graph: one marker per supernode at (token position, layer); hover for details."""
    import plotly.graph_objects as go

    labels = list(groups)
    index = {k: i for i, k in enumerate(labels)}
    n = graph.n_feat
    A = graph.adjacency[:n, :n].abs()
    group_of = t.full((n,), -1, dtype=t.long, device=A.device)
    for k, idx in groups.items():
        group_of[t.as_tensor(idx, dtype=t.long, device=A.device)] = index[k]
    in_graph = group_of >= 0
    rows, cols = t.where((A > 0) & in_graph[:, None] & in_graph[None, :])
    agg: dict[tuple[int, int], float] = {}
    for r, c, w in zip(group_of[rows].tolist(), group_of[cols].tolist(), A[rows, cols].tolist()):
        if r != c:
            agg[(c, r)] = agg.get((c, r), 0.0) + w
    edges = sorted(agg.items(), key=lambda kv: -kv[1])[:top_edges]
    xs = [k[1] for k in labels]
    ys = [k[0] for k in labels]
    fig = go.Figure()
    wmax = max((w for _, w in edges), default=1.0)
    for (src, dst), w in edges:
        fig.add_trace(go.Scatter(x=[xs[src], xs[dst]], y=[ys[src], ys[dst]], mode="lines",
                                 line=dict(width=0.5 + 4 * w / wmax, color="rgba(100,100,100,0.4)"),
                                 hoverinfo="skip", showlegend=False))
    hover, colour = [], []
    for k in labels:
        line = f"layer {k[0]}, position {k[1]} ({graph.token_strs[k[1]]!r})<br>{len(groups[k])} features"
        if effects is not None and k in effects:
            p, m = effects[k]
            line += f"<br>predicted {p:+.3f}, measured {m:+.3f}"
        hover.append(line)
        colour.append(effects[k][1] if effects is not None and k in effects else 0.0)
    sizes = [6 + 3 * np.sqrt(len(groups[k])) for k in labels]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", text=hover, hoverinfo="text", showlegend=False,
                             marker=dict(size=sizes, color=colour, colorscale="RdBu", cmid=0,
                                         colorbar=dict(title="measured"))))
    fig.update_layout(
        xaxis=dict(tickmode="array", tickvals=list(range(graph.n_pos)), ticktext=list(graph.token_strs), title="token"),
        yaxis=dict(title="layer"), height=520, width=950, title="Pruned attribution graph, one marker per supernode",
    )
    return fig
