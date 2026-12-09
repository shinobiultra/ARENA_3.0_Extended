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
    return HookedTransformer.from_pretrained("gpt2-small", hf_model=hf_model, tokenizer=tokenizer, device=device)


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


def plot_prediction_report(reports: dict, title: str = "Does the graph predict interventions?"):
    """Predicted against measured metric change: graph supernodes, same-size random sets, and direct-only predictions."""
    fig, axes = plt.subplots(1, len(reports), figsize=(6.2 * len(reports), 5.6), constrained_layout=True, squeeze=False)
    sc = None
    for ax, (name, rep) in zip(axes[0], reports.items()):
        pred, meas = np.array(rep["predicted"]), np.array(rep["measured"])
        direct = np.array(rep["direct_predicted"])
        sc = ax.scatter(pred, meas, c=rep["layer"], cmap="viridis", vmin=0, vmax=11, s=30, zorder=3,
                        label="graph supernode")
        ax.scatter(rep["random_predicted"], rep["random_measured"], s=14, color="#adb5bd", zorder=2,
                   label="same-size random set")
        ax.scatter(direct, meas, s=24, facecolors="none", edgecolors="#c1121f", lw=0.8, zorder=2,
                   label="direct-only prediction")
        values = np.concatenate([pred, meas, direct, rep["random_predicted"], rep["random_measured"]])
        lo, hi = min(values.min(), -0.2), max(values.max(), 0.2)
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=0.8, ls="--", label="measured = predicted")
        ax.axhline(0, color="#dee2e6", lw=0.6, zorder=0)
        ax.axvline(0, color="#dee2e6", lw=0.6, zorder=0)
        ax.set(xlabel="predicted change in metric (linear graph)", ylabel="measured change in metric (real forward)",
               title=f"{name}\nr = {rep['corr']:.2f} over {len(pred)} supernodes")
        ax.legend(fontsize=7.5, loc="upper left")
    fig.colorbar(sc, ax=axes[0, -1], label="layer")
    fig.suptitle(title)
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
