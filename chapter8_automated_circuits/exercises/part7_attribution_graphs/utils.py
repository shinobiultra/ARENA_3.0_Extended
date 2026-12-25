"""Loading and plotting helpers for [8.7] Circuit Tracing with Attribution Graphs."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch as t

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


def plot_paired_arrows(results: dict[str, dict], n_rows: int = 10, min_move: float = 0.1):
    """The supernodes with the largest predictions, one row each: the prediction, and an arrow from the effect with
    attention free to the effect with attention frozen. Titles give the correlation over all supernodes."""
    fig, axes = plt.subplots(1, len(results), figsize=(7.0 * len(results), 5.4), constrained_layout=True)
    for ax, (name, res) in zip(np.atleast_1d(axes), results.items()):
        pred, free, frozen = (res[k].numpy() for k in ("predicted", "free", "frozen"))
        rows = np.argsort(-np.abs(pred))[:n_rows]
        for y, i in enumerate(rows):
            closer = abs(frozen[i] - pred[i]) < abs(free[i] - pred[i])
            still = abs(frozen[i] - free[i]) < min_move
            colour = GREY if still else BLUE if closer else ORANGE
            ax.axhline(y, color="#f1f3f5", lw=1, zorder=0)
            ax.scatter(free[i], y, s=60, facecolors="white", edgecolors=colour, lw=1.8, zorder=3)
            if still:
                ax.scatter(frozen[i], y, s=22, color=colour, zorder=4)
            else:
                ax.annotate("", (frozen[i], y), (free[i], y), zorder=4,
                            arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.6, shrinkA=4, shrinkB=0, mutation_scale=17))
            ax.scatter(pred[i], y, s=64, marker="D", color=INK, zorder=5)
        shown = np.concatenate([pred[rows], free[rows], frozen[rows], [0.0]])
        pad = 0.06 * np.ptp(shown)
        ax.set_xlim(shown.min() - pad, shown.max() + pad)
        labels = [f"layer {res['keys'][i][0]}, {res['token_strs'][res['keys'][i][1]]!r} (pos {res['keys'][i][1]})" for i in rows]
        ax.set_yticks(range(len(rows)), labels, fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        low, high = res["ci"]
        ax.set(xlabel="change in metric when the supernode is removed",
               title=f"{name}\nall {len(pred)} supernodes: r = {res['r_free']:.2f} free, {res['r_frozen']:.2f} frozen\n"
                     f"shift {res['r_frozen'] - res['r_free']:+.2f}, 95% [{low:+.2f}, {high:+.2f}]")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [
        plt.Line2D([], [], marker="D", ls="", color=INK, ms=7, label="the graph's prediction"),
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=8, label="GPT-2, attention free (arrow starts)"),
        plt.Line2D([], [], color=BLUE, lw=2.6, label="freezing attention: towards the prediction"),
        plt.Line2D([], [], color=ORANGE, lw=2.6, label="freezing attention: away from it"),
        plt.Line2D([], [], marker="o", color=GREY, lw=0, label=f"moves less than {min_move}"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=9, frameon=False)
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


def plot_prompt_shifts(shifts: dict[str, dict[str, dict[str, list[float]]]]):
    """r(predicted, measured) with attention free and frozen, one line per prompt: each task with and without layer 0."""
    subsets = list(next(iter(next(iter(shifts.values())).values())))
    fig, axes = plt.subplots(1, len(shifts) * len(subsets), figsize=(15, 4.3), constrained_layout=True, sharey=True)
    panels = [(task, subset, colour) for (task, colour) in zip(shifts, [ORANGE, BLUE]) for subset in subsets]
    for ax, (task, subset, colour) in zip(axes, panels):
        pairs = {name: runs[subset] for name, runs in shifts[task].items()}
        for pair in pairs.values():
            ax.plot([0, 1], pair, "o-", color=colour, lw=1.6, ms=5, alpha=0.75)
        labels = sorted((pair[1], name) for name, pair in pairs.items())
        y = [value for value, _ in labels]
        for _ in range(200):  # push labels apart until none overlap
            for i in range(len(y) - 1):
                gap = 0.075 - (y[i + 1] - y[i])
                if gap > 0:
                    y[i], y[i + 1] = y[i] - gap / 2, y[i + 1] + gap / 2
        for height, (_, name) in zip(y, labels):
            ax.text(1.08, height, name, va="center", fontsize=8.5, color=INK)
        mean = np.array(list(pairs.values())).mean(0)
        ax.plot([0, 1], mean, "s-", color=INK, lw=2.6, ms=7, label=f"mean: {mean[0]:.2f} to {mean[1]:.2f}")
        ax.axhline(0, color="#dee2e6", lw=0.8, zorder=0)
        ax.set_xticks([0, 1], ["attention\nfree", "attention\nfrozen"])
        ax.set(title=f"{task}, {subset}", xlim=(-0.15, 1.75), ylim=(-0.4, 1.02))
        ax.legend(fontsize=8.5, loc="lower left", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("r(predicted, measured in GPT-2)")
    return fig


def plot_own_world(own_world: dict[str, dict[str, t.Tensor]]):
    """Predicted against measured effect per unit dose, in the replacement model and in GPT-2, everything frozen."""
    fig, axes = plt.subplots(1, len(own_world), figsize=(6.0 * len(own_world), 5.2), constrained_layout=True)
    for ax, (name, runs) in zip(np.atleast_1d(axes), own_world.items()):
        pred = runs["predicted"].numpy()
        coarse, fine, real = (runs[k].numpy() for k in ["replacement model, dose 2%", "replacement model, dose 0.2%", "GPT-2, dose 2%"])
        everything = np.concatenate([pred, coarse, fine, real])
        pad = 0.06 * np.ptp(everything)
        lo, hi = everything.min() - pad, everything.max() + pad
        _diagonal(ax, lo, hi)
        ax.scatter(pred, fine, s=34, marker="s", color=GREY, zorder=2, label="replacement model, dose 0.2%")
        ax.scatter(pred, coarse, s=62, marker="s", facecolors="none", edgecolors=ORANGE, zorder=2, label="replacement model, dose 2%")
        ax.scatter(pred, real, s=30, color=BLUE, zorder=3, label="GPT-2, dose 2%")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="change in metric the graph predicts",
               ylabel="measured change / dose", title=name)
        ax.legend(fontsize=8.5, loc="lower right")
    fig.suptitle("A small part of every supernode removed, attention and LayerNorm frozen: only the MLPs differ")
    return fig


def plot_quiz_runs(runs: dict[str, float], gt: dict, little: t.Tensor, in_own_world: t.Tensor,
                   worlds: dict[str, float], names: dict[str, str]):
    """All the quiz's key runs in one row."""
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2), constrained_layout=True)
    axes[0].bar(["Q1: IG,\n1 step", "Q2: faithfulness,\nparallel path"], [runs["Q1"], runs["Q2"]], color=BLUE, width=0.6)
    axes[0].set(title="Q1 and Q2: planted graph", ylim=(0, 1))
    last = gt["keys"].index((11, max(pos for _, pos in gt["keys"])))
    values = [float(gt["free"][last]), runs["Q3"], float(gt["predicted"][last])]
    axes[1].bar(["all free", "LayerNorm\nfrozen", "graph"], values, color=[GREY, BLUE, INK], width=0.6)
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[1].set(title="Q3: layer 11 on the last ' 17'", ylabel="change in metric")
    layer0 = np.array([layer == 0 for layer, _ in gt["keys"]])
    pred, y = gt["predicted"].numpy(), little.numpy() / 0.02
    axes[2].scatter(pred[~layer0], y[~layer0], s=18, color=BLUE, label="layers 1 to 11")
    axes[2].scatter(pred[layer0], y[layer0], s=26, color=ORANGE, label="layer 0")
    axes[2].axline((0, 0), slope=1, color=INK, lw=0.9, ls="--")
    axes[2].set(title=f"Q4: 2% dose in GPT-2, r = {runs['Q4']:.2f}", xlabel="predicted",
                ylabel="measured / dose")
    axes[2].legend(fontsize=8.5)
    axes[3].scatter(pred, in_own_world, s=18, color=BLUE)
    axes[3].axline((0, 0), slope=1, color=INK, lw=0.9, ls="--")
    axes[3].set(title=f"Q5: replacement model, r = {runs['Q5']:.2f}", xlabel="predicted by the pruned graph", ylabel="measured / dose")
    axes[4].bar([f"{k}: {names[k]}".replace(" frozen", "\nfrozen").replace(" free", "\nfree") for k in worlds],
                list(worlds.values()), color=BLUE, width=0.6)
    axes[4].axhline(0, color=INK, lw=0.8)
    axes[4].set(title="Q6: the 1538 prompt", ylabel="r(predicted, measured)")
    axes[4].tick_params(axis="x", labelsize=8)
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
