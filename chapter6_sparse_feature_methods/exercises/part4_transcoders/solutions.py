# %%


from __future__ import annotations

MAIN = __name__ == "__main__"

import sys
import time
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

import torch as t
import torch.nn as nn
import torch.nn.functional as F

if MAIN:
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import display
    from tqdm.auto import tqdm

chapter = "chapter6_sparse_feature_methods"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
section_dir = root_dir / chapter / "exercises" / "part4_transcoders"
for path in [root_dir, root_dir / chapter / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part1_sae_variants.utils as sae_utils
import part4_transcoders.tests as tests
import part4_transcoders.utils as utils
from part1_sae_variants.solutions import Spliced, batchtopk_encode
from part4_transcoders.utils import TranscoderStep

Activations = namedtuple("Activations", ["x", "y"])  # an MLP's input (after ln2) and output, one row per token

if MAIN:
    device = "cuda" if t.cuda.is_available() else "cpu"
    assets_dir = section_dir / "media"
    assets_dir.mkdir(exist_ok=True)
    print(f"torch={t.__version__} | device={device}")
    if device == "cpu":
        print("No CUDA GPU found: Parts 1 to 3 run on the CPU, and Parts 4 and 5 are skipped.")
    RUN_GPT2 = device == "cuda"

GPT2_REVISION = sae_utils.GPT2_REVISION
RELEASED_TRANSCODERS = ("jacobdunefsky/gpt2small-transcoders", "8f254a3a8cda641cb078137415b6b9503e10fc6b")


@dataclass(frozen=True)
class ToyOrganism:
    input_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    output_names: tuple[str, ...]
    encoder_weight: t.Tensor
    encoder_bias: t.Tensor
    decoder_weight: t.Tensor
    decoder_bias: t.Tensor
    readout: t.Tensor


@dataclass(frozen=True)
class TranscoderOutput:
    pre_acts: t.Tensor
    feature_acts: t.Tensor
    reconstructed_activations: t.Tensor


@dataclass(frozen=True)
class ReconstructionDecomposition:
    feature_components: t.Tensor
    bias_component: t.Tensor
    reconstructed_activations: t.Tensor


@dataclass(frozen=True)
class EdgeAttributions:
    input_to_feature: t.Tensor
    feature_to_score: t.Tensor
    downstream_effects: t.Tensor


@dataclass(frozen=True)
class AttributionEdge:
    source_type: str
    source_id: int
    target_type: str
    target_id: int
    weight: float


@dataclass(frozen=True)
class AttributionGraph:
    feature_ids: tuple[int, ...]
    edges: tuple[AttributionEdge, ...]


@dataclass(frozen=True)
class CausalValidation:
    clean_score: float
    zero_score: float
    retained_score: float
    ablated_score: float
    faithfulness: float
    normalized_damage: float

# %%

def make_toy_organism() -> ToyOrganism:
    """The coloured-shape MLP, written as the transcoder that replaces it exactly."""
    encoder_weight = t.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # red
            [0.0, 1.0, 0.0, 0.0],  # blue
            [0.0, 0.0, 1.0, 0.0],  # square
            [0.0, 0.0, 0.0, 1.0],  # circle
            [1.0, 0.0, 1.0, 0.0],  # red AND square
            [0.0, 1.0, 0.0, 1.0],  # blue AND circle
        ]
    )
    encoder_bias = t.tensor([-0.5, -0.5, -0.5, -0.5, -1.5, -1.5])
    decoder_weight = t.tensor(
        [
            [0.4, 0.0, 0.2],
            [0.0, 0.4, 3.0],
            [0.3, 0.0, 0.0],
            [0.0, 0.3, 2.5],
            [2.0, -0.5, 0.0],
            [-0.5, 2.0, 3.0],
        ]
    )
    return ToyOrganism(
        input_names=("red", "blue", "square", "circle"),
        feature_names=("red", "blue", "square", "circle", "red_square", "blue_circle"),
        output_names=("warm_square", "cool_circle", "style"),
        encoder_weight=encoder_weight,
        encoder_bias=encoder_bias,
        decoder_weight=decoder_weight,
        decoder_bias=t.zeros(3),
        readout=t.tensor([1.0, -1.0, 0.0]),
    )


def make_toy_input(color: str, shape: str) -> t.Tensor:
    """Encode one of the four valid coloured shapes as a binary vector."""
    if color not in {"red", "blue"}:
        raise ValueError("color must be 'red' or 'blue'.")
    if shape not in {"square", "circle"}:
        raise ValueError("shape must be 'square' or 'circle'.")
    return t.tensor([float(color == "red"), float(color == "blue"), float(shape == "square"), float(shape == "circle")])


if MAIN:
    organism = make_toy_organism()
    inputs = make_toy_input("red", "square")
    print("input:", dict(zip(organism.input_names, inputs.tolist())))
    print("readout (warm_square - cool_circle):", organism.readout.tolist())

# %%

def encode(
    inputs: t.Tensor,
    encoder_weight: t.Tensor,
    encoder_bias: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Map MLP inputs to pre-activations and sparse ReLU feature activations."""
    if inputs.shape[-1] != encoder_weight.shape[-1]:
        raise ValueError("inputs last dimension must match encoder input dimension.")
    if encoder_weight.shape[0] != encoder_bias.shape[0]:
        raise ValueError("encoder feature dimension must match encoder_bias.")
    pre_acts = inputs.float() @ encoder_weight.float().T + encoder_bias.float()
    return pre_acts, F.relu(pre_acts)


def decode(
    feature_acts: t.Tensor,
    decoder_weight: t.Tensor,
    decoder_bias: t.Tensor,
) -> t.Tensor:
    """Map sparse feature activations into the replaced MLP's output space."""
    if feature_acts.shape[-1] != decoder_weight.shape[0]:
        raise ValueError("feature dimension must match decoder rows.")
    if decoder_weight.shape[1] != decoder_bias.shape[0]:
        raise ValueError("decoder output dimension must match decoder_bias.")
    return feature_acts.float() @ decoder_weight.float() + decoder_bias.float()


def transcoder_forward(
    inputs: t.Tensor,
    encoder_weight: t.Tensor,
    decoder_weight: t.Tensor,
    *,
    encoder_bias: t.Tensor | None = None,
    decoder_bias: t.Tensor | None = None,
) -> TranscoderOutput:
    """Run the encoder and decoder that replace one MLP computation."""
    encoder_bias = (
        t.zeros(encoder_weight.shape[0], device=inputs.device)
        if encoder_bias is None
        else encoder_bias.to(inputs.device)
    )
    decoder_bias = (
        t.zeros(decoder_weight.shape[1], device=inputs.device)
        if decoder_bias is None
        else decoder_bias.to(inputs.device)
    )
    pre_acts, feature_acts = encode(inputs, encoder_weight, encoder_bias)
    reconstructed = decode(feature_acts, decoder_weight, decoder_bias)
    return TranscoderOutput(pre_acts, feature_acts, reconstructed)


if MAIN:
    tests.test_encoder_decoder_and_forward_recover_exact_mlp(encode, decode, transcoder_forward)

# %%

if MAIN:
    output = transcoder_forward(
        inputs,
        organism.encoder_weight,
        organism.decoder_weight,
        encoder_bias=organism.encoder_bias,
        decoder_bias=organism.decoder_bias,
    )
    print("pre-activations :", output.pre_acts.tolist())
    print("feature acts    :", output.feature_acts.tolist())
    print("reconstruction  :", [round(v, 2) for v in output.reconstructed_activations.tolist()])
    print("score           :", round(float(output.reconstructed_activations @ organism.readout), 2))

# %%

def reconstruction_decomposition(
    feature_acts: t.Tensor,
    decoder_weight: t.Tensor,
    decoder_bias: t.Tensor,
) -> ReconstructionDecomposition:
    """Decompose a reconstruction into one vector per feature plus decoder bias."""

    if feature_acts.shape[-1] != decoder_weight.shape[0]:
        raise ValueError("feature dimension must match decoder rows.")
    feature_components = feature_acts.float().unsqueeze(-1) * decoder_weight.float()
    reconstructed = feature_components.sum(dim=-2) + decoder_bias.float()
    return ReconstructionDecomposition(feature_components, decoder_bias.float(), reconstructed)


if MAIN:
    decomposition = reconstruction_decomposition(output.feature_acts, organism.decoder_weight, organism.decoder_bias)
    for name, vector in zip(organism.feature_names, decomposition.feature_components):
        if vector.abs().sum() > 0:
            print(f"{name:11s} writes {[round(v, 3) for v in vector.tolist()]}")
    print("sum + bias =", [round(v, 3) for v in decomposition.reconstructed_activations.tolist()])

# %%

def feature_edge_attributions(
    inputs: t.Tensor,
    pre_acts: t.Tensor,
    feature_acts: t.Tensor,
    encoder_weight: t.Tensor,
    encoder_bias: t.Tensor,
    decoder_weight: t.Tensor,
    readout: t.Tensor,
) -> EdgeAttributions:
    """Compute exact signed path attributions in the locally linear ReLU model."""
    if inputs.ndim != 1 or pre_acts.ndim != 1 or feature_acts.ndim != 1:
        raise ValueError("This local graph exercise expects one unbatched example.")
    if inputs.shape[0] != encoder_weight.shape[1]:
        raise ValueError("input dimension must match encoder columns.")
    if pre_acts.shape != feature_acts.shape or pre_acts.shape[0] != encoder_weight.shape[0]:
        raise ValueError("pre_acts and feature_acts must match the encoder feature dimension.")
    downstream_effects = decoder_weight.float() @ readout.float()
    gates = pre_acts.gt(0).float()
    input_terms = inputs.float().unsqueeze(-1) * encoder_weight.float().T
    bias_terms = encoder_bias.float().unsqueeze(0)
    local_terms = t.cat([input_terms, bias_terms], dim=0)
    input_to_feature = local_terms * gates.unsqueeze(0) * downstream_effects.unsqueeze(0)
    feature_to_score = feature_acts.float() * downstream_effects
    return EdgeAttributions(input_to_feature, feature_to_score, downstream_effects)


if MAIN:
    tests.test_feature_edge_attributions_are_exact_and_conserved(transcoder_forward, feature_edge_attributions)

# %%

if MAIN:
    attributions = feature_edge_attributions(
        inputs,
        output.pre_acts,
        output.feature_acts,
        organism.encoder_weight,
        organism.encoder_bias,
        organism.decoder_weight,
        organism.readout,
    )
    for j, name in enumerate(organism.feature_names):
        column = attributions.input_to_feature[:, j]
        if column.abs().sum() > 0:
            paths = ", ".join(f"{s}:{v:+.2f}" for s, v in zip((*organism.input_names, "bias"), column.tolist()) if v)
            print(f"{name:11s} paths [{paths}] -> contributes {attributions.feature_to_score[j]:+.2f} to the score")

# %%

def extract_attribution_graph(
    input_to_feature: t.Tensor,
    feature_to_score: t.Tensor,
    *,
    top_k_features: int,
    min_abs_edge: float = 1e-8,
) -> AttributionGraph:
    """Keep the strongest feature nodes and every nonzero incoming signed edge."""
    if input_to_feature.ndim != 2:
        raise ValueError("input_to_feature must have shape (sources, features).")
    if input_to_feature.shape[1] != feature_to_score.shape[0]:
        raise ValueError("feature dimensions must match.")
    if top_k_features <= 0:
        raise ValueError("top_k_features must be positive.")
    ranked = sorted(
        range(feature_to_score.numel()),
        key=lambda feature_id: (-abs(float(feature_to_score[feature_id].item())), feature_id),
    )
    selected = tuple(
        feature_id for feature_id in ranked if abs(float(feature_to_score[feature_id].item())) > min_abs_edge
    )[:top_k_features]
    edges: list[AttributionEdge] = []
    bias_source = input_to_feature.shape[0] - 1
    for feature_id in selected:
        for source_id in range(input_to_feature.shape[0]):
            weight = float(input_to_feature[source_id, feature_id].item())
            if abs(weight) <= min_abs_edge:
                continue
            edges.append(
                AttributionEdge(
                    source_type="bias" if source_id == bias_source else "input",
                    source_id=0 if source_id == bias_source else source_id,
                    target_type="feature",
                    target_id=feature_id,
                    weight=weight,
                )
            )
        edges.append(AttributionEdge("feature", feature_id, "score", 0, float(feature_to_score[feature_id].item())))
    return AttributionGraph(feature_ids=selected, edges=tuple(edges))


if MAIN:
    tests.test_graph_extraction_recovers_known_ground_truth(extract_attribution_graph)

# %%

def plot_attribution_graph(
    organism: ToyOrganism,
    edge_attributions: EdgeAttributions,
    graph: AttributionGraph,
    *,
    save_path: Path | None = None,
):
    """Plot the exact signed edge heatmap and extracted graph."""

    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    matrix = edge_attributions.input_to_feature.detach().cpu()
    source_names = (*organism.input_names, "encoder bias")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    limit = float(matrix.abs().max().item())
    image = axes[0].imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axes[0].set_xticks(range(len(organism.feature_names)), organism.feature_names, rotation=35, ha="right")
    axes[0].set_yticks(range(len(source_names)), source_names)
    axes[0].set_title("Exact signed path attribution")
    axes[0].set_xlabel("target feature")
    axes[0].set_ylabel("source")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = float(matrix[row, col].item())
            if abs(value) > 1e-8:
                axes[0].text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=axes[0], shrink=0.78, label="contribution to score")

    ax = axes[1]
    ax.set_title("Recovered graph for red square")
    ax.set_xlim(-0.15, 2.2)
    ax.set_ylim(-0.7, 4.7)
    ax.axis("off")
    source_pos = {i: (0.0, 4.0 - i) for i in range(len(organism.input_names))}
    bias_pos = (0.0, -0.25)
    feature_pos = {feature_id: (1.05, 3.4 - rank * 1.4) for rank, feature_id in enumerate(graph.feature_ids)}
    target_pos = (2.05, 2.0)
    for source_id, position in source_pos.items():
        ax.scatter(*position, s=850, color="#d7e8f5", edgecolor="#234", zorder=3)
        ax.text(*position, organism.input_names[source_id], ha="center", va="center", fontsize=9, zorder=4)
    ax.scatter(*bias_pos, s=850, color="#ece7df", edgecolor="#543", zorder=3)
    ax.text(*bias_pos, "bias", ha="center", va="center", fontsize=9, zorder=4)
    for feature_id, position in feature_pos.items():
        ax.scatter(*position, s=1100, color="#f2d6a2", edgecolor="#543", zorder=3)
        ax.text(*position, organism.feature_names[feature_id], ha="center", va="center", fontsize=9, zorder=4)
    ax.scatter(*target_pos, s=1200, color="#d8ead2", edgecolor="#243", zorder=3)
    ax.text(*target_pos, "warm - cool", ha="center", va="center", fontsize=9, zorder=4)
    max_weight = max(abs(edge.weight) for edge in graph.edges)
    for edge in graph.edges:
        if edge.target_type == "feature":
            start = bias_pos if edge.source_type == "bias" else source_pos[edge.source_id]
            end = feature_pos[edge.target_id]
        else:
            start = feature_pos[edge.source_id]
            end = target_pos
        color = "#0b6e4f" if edge.weight > 0 else "#b42318"
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=0.8 + 3.0 * abs(edge.weight) / max_weight,
                color=color,
                alpha=0.85,
                shrinkA=22,
                shrinkB=25,
                connectionstyle="arc3,rad=0.04",
                zorder=2,
            )
        )
        if edge.target_type == "score":
            midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            ax.text(*midpoint, f"{edge.weight:+.2f}", fontsize=7, color=color, ha="center", va="center")
    ax.text(0.0, 4.55, "inputs", ha="center", weight="bold")
    ax.text(1.05, 4.55, "active features", ha="center", weight="bold")
    ax.text(2.05, 4.55, "target", ha="center", weight="bold")
    ax.text(1.05, -0.55, "green: positive    red: inhibitory", ha="center", fontsize=8)
    fig.suptitle("Toy ground truth: every displayed edge is analytically exact", fontsize=14, weight="bold")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


if MAIN:
    graph = extract_attribution_graph(attributions.input_to_feature, attributions.feature_to_score, top_k_features=3)
    print("recovered features:", [organism.feature_names[i] for i in graph.feature_ids])
    print("recovered edges   :", len(graph.edges))
    fig = plot_attribution_graph(organism, attributions, graph)
    plt.show()

# %%

def edge_conservation_score(edges: tuple[AttributionEdge, ...] | list[AttributionEdge], n_features: int) -> float:
    """Measure whether incoming signed paths agree with each feature-to-score edge."""
    incoming = t.zeros(n_features)
    outgoing = t.zeros(n_features)
    for edge in edges:
        if edge.target_type == "feature":
            incoming[edge.target_id] += edge.weight
        elif edge.source_type == "feature" and edge.target_type == "score":
            outgoing[edge.source_id] += edge.weight
    denominator = outgoing.abs().sum().item()
    if denominator == 0:
        return 1.0 if incoming.abs().sum().item() == 0 else 0.0
    score = 1.0 - (incoming - outgoing).abs().sum().item() / denominator
    return max(0.0, score)


if MAIN:
    tests.test_edge_conservation_score(edge_conservation_score)

# %%

def shuffle_input_edge_targets(
    edges: tuple[AttributionEdge, ...] | list[AttributionEdge],
    *,
    n_features: int,
    shift: int = 1,
) -> tuple[AttributionEdge, ...]:
    """Cyclically move incoming edges while leaving feature-to-score edges fixed."""

    if n_features <= 1:
        raise ValueError("n_features must be greater than one.")
    shift %= n_features
    return tuple(
        AttributionEdge(
            edge.source_type,
            edge.source_id,
            edge.target_type,
            (edge.target_id + shift) % n_features if edge.target_type == "feature" else edge.target_id,
            edge.weight,
        )
        for edge in edges
    )


if MAIN:
    n_features = len(organism.feature_names)
    shuffled_edges = shuffle_input_edge_targets(graph.edges, n_features=n_features)
    print("exact graph conservation   :", round(edge_conservation_score(graph.edges, n_features), 5))
    print("shuffled targets conservation:", round(edge_conservation_score(shuffled_edges, n_features), 5))

# %%

def intervene_features(feature_acts: t.Tensor, feature_ids: list[int] | tuple[int, ...], *, mode: str) -> t.Tensor:
    """Keep or ablate chosen features before decoding."""

    if feature_acts.ndim != 1:
        raise ValueError("This intervention exercise expects one feature vector.")
    ids = t.as_tensor(feature_ids, dtype=t.long, device=feature_acts.device)
    if ids.numel() and (ids.min().item() < 0 or ids.max().item() >= feature_acts.numel()):
        raise ValueError("feature id out of range.")
    mask = t.zeros_like(feature_acts)
    mask[ids] = 1.0
    if mode == "keep":
        return feature_acts * mask
    if mode == "ablate":
        return feature_acts * (1.0 - mask)
    raise ValueError("mode must be 'keep' or 'ablate'.")


def causal_validate_graph(
    feature_acts: t.Tensor,
    decoder_weight: t.Tensor,
    decoder_bias: t.Tensor,
    readout: t.Tensor,
    feature_ids: list[int] | tuple[int, ...],
) -> CausalValidation:
    """Rerun the decoder after graph retention and ablation interventions."""

    def score(acts: t.Tensor) -> float:
        return float((decode(acts, decoder_weight, decoder_bias) @ readout.float()).item())

    clean_score = score(feature_acts)
    zero_score = score(t.zeros_like(feature_acts))
    retained_score = score(intervene_features(feature_acts, feature_ids, mode="keep"))
    ablated_score = score(intervene_features(feature_acts, feature_ids, mode="ablate"))
    scale = max(abs(clean_score - zero_score), 1e-12)
    return CausalValidation(
        clean_score,
        zero_score,
        retained_score,
        ablated_score,
        1.0 - abs(clean_score - retained_score) / scale,
        abs(clean_score - ablated_score) / scale,
    )


def faithfulness_curve(
    feature_acts: t.Tensor,
    decoder_weight: t.Tensor,
    decoder_bias: t.Tensor,
    readout: t.Tensor,
    ranking: list[int] | tuple[int, ...],
    *,
    max_k: int,
) -> t.Tensor:
    """Evaluate graph retention faithfulness for prefixes of a feature ranking."""

    if max_k <= 0 or max_k > len(ranking):
        raise ValueError("max_k must be between one and the ranking length.")
    return t.tensor(
        [
            causal_validate_graph(feature_acts, decoder_weight, decoder_bias, readout, list(ranking[:k])).faithfulness
            for k in range(1, max_k + 1)
        ]
    )


def reconstruction_only_ranking(decoder_weight: t.Tensor) -> tuple[int, ...]:
    """Rank features by decoder norm, a behavior-agnostic reconstruction baseline."""

    norms = decoder_weight.float().norm(dim=-1)
    return tuple(sorted(range(norms.numel()), key=lambda i: (-float(norms[i].item()), i)))


if MAIN:
    tests.test_causal_validate_graph(causal_validate_graph)

# %%

def plot_signature_result(
    curves: dict[str, t.Tensor],
    damages: dict[str, float],
    edge_scores: dict[str, float],
    *,
    save_path: Path | None = None,
):
    """Plot intervention faithfulness and the required negative controls."""

    import matplotlib.pyplot as plt

    colors = {
        "discovered graph": "#0b6e4f",
        "same-size random": "#6b7280",
        "shuffled features": "#b42318",
        "reconstruction-only": "#a15c00",
    }
    markers = {
        "discovered graph": "o",
        "same-size random": "s",
        "shuffled features": "^",
        "reconstruction-only": "D",
    }
    x_offsets = {
        "discovered graph": 0.0,
        "same-size random": -0.07,
        "shuffled features": 0.0,
        "reconstruction-only": 0.07,
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ks = range(1, len(next(iter(curves.values()))) + 1)
    for label, values in curves.items():
        x_values = [k + x_offsets[label] for k in ks]
        axes[0].plot(
            x_values,
            values.tolist(),
            marker=markers[label],
            linewidth=2.2,
            label=label,
            color=colors[label],
        )
    axes[0].set_title("Retention faithfulness")
    axes[0].set_xlabel("features retained (k)")
    axes[0].set_ylabel("faithfulness")
    axes[0].set_xticks(list(ks))
    axes[0].set_ylim(-0.04, 1.06)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    labels = list(damages)
    axes[1].bar(range(len(labels)), [damages[label] for label in labels], color=[colors[label] for label in labels])
    axes[1].set_title("Ablation damage at k=3")
    axes[1].set_ylabel("normalized score damage")
    axes[1].set_xticks(range(len(labels)), labels, rotation=28, ha="right")
    axes[1].set_ylim(0, 1.06)
    axes[1].grid(axis="y", alpha=0.25)
    for index, label in enumerate(labels):
        axes[1].text(index, damages[label] + 0.025, f"{damages[label]:.2f}", ha="center", fontsize=8)
    edge_labels = list(edge_scores)
    axes[2].bar(range(len(edge_labels)), [edge_scores[label] for label in edge_labels], color=["#356aa0", "#b42318"])
    axes[2].set_title("Incoming-edge conservation")
    axes[2].set_ylabel("conservation score")
    axes[2].set_xticks(range(len(edge_labels)), edge_labels, rotation=20, ha="right")
    axes[2].set_ylim(0, 1.06)
    axes[2].grid(axis="y", alpha=0.25)
    for index, label in enumerate(edge_labels):
        axes[2].text(index, edge_scores[label] + 0.025, f"{edge_scores[label]:.2f}", ha="center", fontsize=8)
    fig.suptitle(
        "Signature result: the recovered graph survives interventions; controls fail", fontsize=14, weight="bold"
    )
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


if MAIN:
    rankings = {
        "discovered graph": graph.feature_ids,
        "same-size random": (3, 1, 2),
        "shuffled features": (5, 1, 3),
        "reconstruction-only": reconstruction_only_ranking(organism.decoder_weight)[:3],
    }
    curves = {
        label: faithfulness_curve(
            output.feature_acts, organism.decoder_weight, organism.decoder_bias, organism.readout, ranking, max_k=3
        )
        for label, ranking in rankings.items()
    }
    damages = {
        label: causal_validate_graph(
            output.feature_acts, organism.decoder_weight, organism.decoder_bias, organism.readout, ranking
        ).normalized_damage
        for label, ranking in rankings.items()
    }
    edge_scores = {
        "exact targets": edge_conservation_score(graph.edges, n_features),
        "shuffled targets": edge_conservation_score(shuffled_edges, n_features),
    }
    fig = plot_signature_result(curves, damages, edge_scores)
    plt.show()
    for label, values in curves.items():
        print(f"{label:20s} faithfulness at k=1,2,3: {[round(float(v), 5) for v in values]}")
    print(
        "ablation damage, graph / random:",
        round(damages["discovered graph"], 5),
        "/",
        round(damages["same-size random"], 5),
    )
    print(
        "conservation, exact / shuffled :",
        round(edge_scores["exact targets"], 5),
        "/",
        round(edge_scores["shuffled targets"], 5),
    )

# %%

if MAIN:
    color = "red"  # "red" or "blue"
    shape = "circle"  # "square" or "circle"
    top_k_features = 3

    play_input = make_toy_input(color, shape)
    play_output = transcoder_forward(
        play_input,
        organism.encoder_weight,
        organism.decoder_weight,
        encoder_bias=organism.encoder_bias,
        decoder_bias=organism.decoder_bias,
    )
    play_attributions = feature_edge_attributions(
        play_input,
        play_output.pre_acts,
        play_output.feature_acts,
        organism.encoder_weight,
        organism.encoder_bias,
        organism.decoder_weight,
        organism.readout,
    )
    play_graph = extract_attribution_graph(
        play_attributions.input_to_feature, play_attributions.feature_to_score, top_k_features=top_k_features
    )
    play_validation = causal_validate_graph(
        play_output.feature_acts,
        organism.decoder_weight,
        organism.decoder_bias,
        organism.readout,
        play_graph.feature_ids,
    )
    print("active features:", [organism.feature_names[i] for i in play_graph.feature_ids])
    print("score:", round(play_validation.clean_score, 5), "| faithfulness:", round(play_validation.faithfulness, 5))
    fig = plot_attribution_graph(organism, play_attributions, play_graph)
    plt.show()

# %%

LAYER = 8


@t.no_grad()
def collect_mlp_activations(model, tokens: t.Tensor, layer: int, batch_size: int = 64) -> Activations:
    """The MLP's input (after ln2) and output at `layer`, one row per token, skipping each window's first position."""
    hooks = [f"blocks.{layer}.ln2.hook_normalized", f"blocks.{layer}.hook_mlp_out"]
    inputs, outputs = [], []
    for start in range(0, tokens.shape[0], batch_size):
        _, cache = model.run_with_cache(tokens[start : start + batch_size], names_filter=hooks, stop_at_layer=layer + 1)
        inputs.append(cache[hooks[0]][:, 1:].reshape(-1, cache[hooks[0]].shape[-1]))
        outputs.append(cache[hooks[1]][:, 1:].reshape(-1, cache[hooks[1]].shape[-1]))
    return Activations(t.cat(inputs), t.cat(outputs))

# %%

if MAIN:
    if RUN_GPT2:
        from huggingface_hub import hf_hub_download  # noqa: F401  (the released transcoders are downloaded in Part 5)
        from transformer_lens import HookedTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_model = AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION)
        hf_tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
        gpt2 = HookedTransformer.from_pretrained("gpt2-small", hf_model=hf_model, tokenizer=hf_tokenizer, device=device)
        gpt2.requires_grad_(False)
        train_tokens = sae_utils.load_pile_tokens(hf_tokenizer, 2400)
        eval_tokens = sae_utils.load_pile_tokens(hf_tokenizer, 300, skip=2400)  # different documents
        train_data = collect_mlp_activations(gpt2, train_tokens, LAYER)
        eval_data = collect_mlp_activations(gpt2, eval_tokens, LAYER)
        mean_mlp_output = train_data.y.mean(dim=0)
        print(f"{train_data.x.shape[0]:,} training tokens, {eval_data.x.shape[0]:,} held-out tokens")
        norms = (train_data.x.norm(dim=-1).mean(), train_data.y.norm(dim=-1).mean())
        print(f"mean norm: MLP input {norms[0]:.1f}, MLP output {norms[1]:.1f}")

# %%

class Transcoder(nn.Module):
    """A sparse dictionary from `d_in` to `d_out`. With `skip=True` it adds a linear path from input to output.

    Sparsity comes from BatchTopK (6.1): while training, the `k * batch` largest activations in the batch are kept.
    At evaluation the layer uses a fixed threshold, the running average of the smallest kept activation, so each
    token is handled on its own.
    """

    def __init__(self, d_in: int, d_out: int, width: int, skip: bool = False, k: int = 32, seed: int = 0):
        super().__init__()
        generator = t.Generator().manual_seed(seed)
        self.k, self.skip = k, skip
        self.W_enc = nn.Parameter(t.randn(d_in, width, generator=generator) / d_in**0.5)
        self.b_enc = nn.Parameter(t.zeros(width))
        self.W_dec = nn.Parameter(F.normalize(t.randn(width, d_out, generator=generator), dim=-1))
        self.b_dec = nn.Parameter(t.zeros(d_out))
        self.W_skip = nn.Parameter(t.zeros(d_in, d_out)) if skip else None
        self.register_buffer("threshold", t.zeros(()))

    def encode(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        """Pre-activations and BatchTopK feature activations."""
        pre_acts = x @ self.W_enc + self.b_enc
        if self.training:
            acts = batchtopk_encode(pre_acts, self.k)
            with t.no_grad():
                kept = acts[acts > 0]
                if kept.numel():
                    lowest = kept.min()
                    self.threshold.copy_(lowest if self.threshold == 0 else 0.99 * self.threshold + 0.01 * lowest)
        else:
            acts = batchtopk_encode(pre_acts, self.k, self.threshold)
        return pre_acts, acts

    def forward(self, x: t.Tensor) -> TranscoderStep:
        """Encode `x`, decode the features into the output space and, for a skip transcoder, add `x @ W_skip`."""
        pre_acts, acts = self.encode(x)
        reconstruction = acts @ self.W_dec + self.b_dec
        if self.W_skip is not None:
            reconstruction = reconstruction + x @ self.W_skip
        return TranscoderStep(reconstruction, acts, pre_acts)


if MAIN:
    tests.test_transcoder_forward(Transcoder)

# %%

def transcoder_loss(reconstruction: t.Tensor, target: t.Tensor) -> t.Tensor:
    """Fraction of the target's variance left unexplained: 0 is perfect, 1 is no better than predicting the mean."""
    unexplained = (reconstruction - target).pow(2).sum()
    total = (target - target.mean(dim=0)).pow(2).sum()
    return unexplained / total


if MAIN:
    tests.test_transcoder_loss(transcoder_loss)

# %%

def train_dictionary(
    kind: str,
    data: Activations,
    *,
    k: int = 32,
    width: int = 6144,
    steps: int = 3000,
    lr: float = 1e-3,
    batch_size: int = 2048,
    seed: int = 0,
    progress: bool = True,
) -> Transcoder:
    """Train an "sae" (reads the MLP output) or a "transcoder" or "skip" one (read its input) to predict the output."""
    reads = data.y if kind == "sae" else data.x
    dictionary = Transcoder(reads.shape[1], data.y.shape[1], width, skip=kind == "skip", k=k, seed=seed).to(
        reads.device
    )
    dictionary.b_dec.data = data.y.mean(dim=0).clone()
    optimizer = t.optim.Adam(dictionary.parameters(), lr=lr)
    scheduler = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = t.Generator(device=reads.device).manual_seed(seed)
    dictionary.train()
    for _ in tqdm(range(steps), desc=f"{kind} (k={k})", disable=not progress):
        rows = t.randint(0, reads.shape[0], (batch_size,), device=reads.device, generator=generator)
        loss = transcoder_loss(dictionary(reads[rows]).reconstruction, data.y[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with t.no_grad():  # keep each decoder row at unit length, so a feature's activation sets its size
            dictionary.W_dec.div_(dictionary.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    return dictionary.eval()

# %%

@t.no_grad()
def splice_mlp(
    model, layer: int, dictionary, tokens: t.Tensor, *, reads: str, ablate_to: t.Tensor, batch_size: int = 64
) -> Spliced:
    """Fraction of the model's loss kept when `dictionary` replaces the MLP at `layer` (6.1's loss recovered).

    `reads` is "input" (the MLP's input, after ln2, as a transcoder does) or "output" (the MLP's own output, as an SAE
    does). The MLP output at every position except the first is replaced by `dictionary(...).reconstruction`. The 0%
    end of the scale replaces it with the constant `ablate_to` instead.
    """
    input_hook, output_hook = f"blocks.{layer}.ln2.hook_normalized", f"blocks.{layer}.hook_mlp_out"
    saved = {}

    def save_input(act, hook):
        saved["input"] = act

    def splice_hook(act, hook):
        act = act.clone()
        source = saved["input"] if reads == "input" else act
        act[:, 1:] = dictionary(source[:, 1:]).reconstruction
        return act

    def ablate_hook(act, hook):
        act = act.clone()
        act[:, 1:] = ablate_to
        return act

    def mean_loss(hooks):
        losses = [
            model.run_with_hooks(tokens[i : i + batch_size], return_type="loss", fwd_hooks=hooks)
            for i in range(0, tokens.shape[0], batch_size)
        ]
        return float(t.stack(losses).mean())

    clean = mean_loss([])
    zero = mean_loss([(output_hook, ablate_hook)])
    spliced = mean_loss([(input_hook, save_input), (output_hook, splice_hook)])
    return Spliced((zero - spliced) / (zero - clean), clean, zero, spliced)


if MAIN:
    tests.test_splice_mlp(splice_mlp)

# %%

if MAIN:
    if RUN_GPT2:
        from part1_sae_variants.solutions import ce_loss_recovered

        check_sae = train_dictionary("sae", train_data, width=1024, steps=300, progress=False)
        SAEOutput = namedtuple("SAEOutput", ["reconstruction"])
        mine = splice_mlp(
            gpt2, LAYER, check_sae, eval_tokens[:64], reads="output", ablate_to=t.zeros(768, device=device)
        )
        theirs = ce_loss_recovered(
            gpt2, lambda x: SAEOutput(check_sae(x).reconstruction), eval_tokens[:64], f"blocks.{LAYER}.hook_mlp_out"
        )
        print(f"splice_mlp: {mine.recovered:.4f} | 6.1's ce_loss_recovered: {theirs.recovered:.4f}")
        assert abs(mine.recovered - theirs.recovered) < 1e-4
        del check_sae

# %%

TRAIN_STEPS = 6000  # under a minute per dictionary on a laptop GPU

if MAIN:
    if RUN_GPT2:
        dictionaries = {}
        rows = {}
        for kind in ("sae", "transcoder", "skip"):
            dictionaries[kind] = train_dictionary(kind, train_data, k=32, steps=TRAIN_STEPS)
            rows[kind] = utils.evaluate_dictionary(
                gpt2, LAYER, dictionaries[kind], kind, eval_tokens, eval_data, mean_mlp_output, splice_mlp
            )
        display(pd.DataFrame(rows).T.round(3))

# %%

if MAIN:
    if RUN_GPT2:
        results = {(kind, 32): rows[kind] for kind in rows}
        for kind in ("sae", "transcoder", "skip"):
            dictionary = train_dictionary(kind, train_data, k=64, steps=TRAIN_STEPS)
            results[(kind, 64)] = utils.evaluate_dictionary(
                gpt2, LAYER, dictionary, kind, eval_tokens, eval_data, mean_mlp_output, splice_mlp
            )
            del dictionary
        released_layer8 = utils.load_released_transcoder(LAYER, *RELEASED_TRANSCODERS, device=device)
        released = utils.evaluate_dictionary(
            gpt2, LAYER, released_layer8, "transcoder", eval_tokens, eval_data, mean_mlp_output, splice_mlp
        )
        fig = utils.plot_loss_recovered(results, released)
        plt.show()
        display(pd.DataFrame({f"{kind} k={k}": row for (kind, k), row in results.items()}).T.round(3))
        print(f"released layer-8 transcoder: L0 {released['L0']:.1f}, loss recovered {released['loss recovered']:.3f}")

# %%

def virtual_weights(
    decoder_l: t.Tensor, encoder_next: t.Tensor, target_ids: t.Tensor | list[int] | None = None
) -> t.Tensor:
    """Weight from each layer-l feature to each layer-(l+1) feature: decoder vector dotted with encoder vector.

    `decoder_l` is `(features_l, d_model)` and `encoder_next` is `(d_model, features_next)`. With `target_ids`, only
    those layer-(l+1) features are returned, so the full matrix never has to exist.
    """
    if target_ids is not None:
        encoder_next = encoder_next[:, target_ids]
    return decoder_l @ encoder_next


if MAIN:
    tests.test_virtual_weights(virtual_weights)

# %%

@t.no_grad()
def ablation_check(
    model, source, target, layer: int, tokens: t.Tensor, position: int, target_feature: int, shuffle_seed: int = 0
):
    """For one prompt: what virtual weights predict, and what removing each active layer-`layer` feature really does.

    The target is one feature of the next layer's transcoder. Predicted effect of a source feature: its activation times
    its virtual weight. Measured effect: the drop in the target's pre-activation when the source's contribution
    (activation times decoder vector) is subtracted from the MLP output at `position`. The control repeats the
    prediction with the decoder rows shuffled among features.
    """
    out_hook, next_input = f"blocks.{layer}.hook_mlp_out", f"blocks.{layer + 1}.ln2.hook_normalized"
    prefix = tokens[:, : position + 1]
    _, cache = model.run_with_cache(
        prefix, names_filter=[f"blocks.{layer}.ln2.hook_normalized", next_input], stop_at_layer=layer + 2
    )
    acts = F.relu(cache[f"blocks.{layer}.ln2.hook_normalized"][0, position] @ source.W_enc + source.b_enc)
    active = acts.nonzero().squeeze(-1)
    clean_pre = cache[next_input][0, position] @ target.W_enc[:, target_feature] + target.b_enc[target_feature]
    weights = virtual_weights(source.W_dec, target.W_enc, [target_feature])[:, 0]
    shuffled = virtual_weights(
        source.W_dec[
            t.randperm(source.W_dec.shape[0], generator=t.Generator().manual_seed(shuffle_seed)).to(acts.device)
        ],
        target.W_enc,
        [target_feature],
    )[:, 0]

    def remove_each(act, hook):
        act = act.clone()
        act[t.arange(len(active)), position] -= acts[active, None] * source.W_dec[active]
        return act

    saved = {}
    model.run_with_hooks(
        prefix.expand(len(active), -1),
        stop_at_layer=layer + 2,
        fwd_hooks=[(out_hook, remove_each), (next_input, lambda act, hook: saved.update(x=act))],
    )
    ablated_pre = saved["x"][:, position] @ target.W_enc[:, target_feature] + target.b_enc[target_feature]
    return acts[active] * weights[active], acts[active] * shuffled[active], clean_pre - ablated_pre

# %%

@t.no_grad()
def run_ablation_checks(model, source, target, layer, token_windows, position=60, n_prompts=20):
    """One `ablation_check` per prompt, on the layer-(l+1) feature that is most active at `position`."""
    checks = []
    for i in range(n_prompts):
        window = token_windows[i : i + 1]
        _, cache = model.run_with_cache(
            window[:, : position + 1], names_filter=[f"blocks.{layer + 1}.ln2.hook_normalized"], stop_at_layer=layer + 2
        )
        target_acts = F.relu(
            cache[f"blocks.{layer + 1}.ln2.hook_normalized"][0, position] @ target.W_enc + target.b_enc
        )
        feature = int(target_acts.argmax())
        predicted, shuffled, measured = ablation_check(
            model, source, target, layer, window, position, feature, shuffle_seed=i
        )
        checks.append({"target": feature, "predicted": predicted, "shuffled": shuffled, "measured": measured})
    return checks

# %%

if MAIN:
    if RUN_GPT2:
        released_layer7 = utils.load_released_transcoder(7, *RELEASED_TRANSCODERS, device=device)
        checks = run_ablation_checks(gpt2, released_layer7, released_layer8, 7, eval_tokens)
        summary = utils.summarise_checks(checks)
        print(f"{summary['n_sources']:.0f} active layer-7 features per prompt on average, 20 prompts")
        print(
            f"rank correlation, prediction vs measurement: virtual weights {summary['spearman']:.3f}, "
            f"shuffled decoder rows {summary['spearman_shuffled']:.3f}"
        )
        print(
            f"prompts where the 5 largest predicted effects include the largest measured one: "
            f"{summary['top5_hit']:.2f} (shuffled {summary['top5_hit_shuffled']:.2f})"
        )

# %%

if MAIN:
    if RUN_GPT2:
        fig = utils.plot_virtual_weight_check(checks)
        plt.show()

# %%

if MAIN:
    if RUN_GPT2:
        feature = checks[0]["target"]  # change me: any id from 0 to 24,575

        layer7_data = collect_mlp_activations(gpt2, eval_tokens, 7)
        print(f"layer-8 feature {feature}")
        utils.show_top_windows(gpt2, eval_tokens, released_layer8, eval_data.x, feature, n=5)
        sources = virtual_weights(released_layer7.W_dec, released_layer8.W_enc, [feature])[:, 0].topk(5)
        for weight, source in zip(sources.values.tolist(), sources.indices.tolist()):
            print(f"\nlayer-7 feature {source}, virtual weight {weight:+.3f}")
            utils.show_top_windows(gpt2, eval_tokens, released_layer7, layer7_data.x, source, n=2)

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # e.g. "C < B = A": lowest to highest, = for a tie within 0.03
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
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
        "Q1": Interval("a", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("B < C = A"),
        "Q4": Interval("b", points=4),
        "Q5": Interval("d", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES_Q1 = [0.3, 0.5, 0.7, 0.9]
EDGES_Q2 = [0.0, 0.3, 0.7, 1.1]
EDGES_Q4 = [0.5, 0.7, 0.85, 0.95]
EDGES_Q5 = [0.05, 0.2, 0.35, 0.5]

if MAIN:
    toy_args = (output.feature_acts, organism.decoder_weight, organism.decoder_bias, organism.readout)
    q1 = causal_validate_graph(*toy_args, [0, 2]).faithfulness
    q2 = causal_validate_graph(*toy_args, [4]).ablated_score
    print(f"Q1: keep red and square only: faithfulness {q1:.5f}")
    print(f"Q2: ablate only red_square: score left {q2:.5f}")
    assert letter(q1, EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    fig, (ax_toy, ax_q3, ax_q4, ax_q5) = plt.subplots(1, 4, figsize=(16, 4.2), constrained_layout=True)
    ax_toy.bar(["Q1\nkeep red,\nsquare", "Q2\nablate\nred_square"], [q1, q2], color="#2a6f97")
    ax_toy.set(title="Toy: faithfulness (Q1), score left (Q2)", ylim=(0, 1.0))
    if RUN_GPT2:
        q3_rows = {}
        for run, kind in zip("ABC", ("sae", "transcoder", "skip")):
            dictionary = train_dictionary(kind, train_data, k=16, steps=TRAIN_STEPS)
            q3_rows[run] = utils.evaluate_dictionary(
                gpt2, LAYER, dictionary, kind, eval_tokens, eval_data, mean_mlp_output, splice_mlp
            )
        q3_values = {run: row["loss recovered"] for run, row in q3_rows.items()}
        q3_ranking = Ranking.from_values(q3_values, eps=0.03)
        print(
            "Q3: loss recovered at 16 active features:",
            {run: round(v, 3) for run, v in q3_values.items()},
            "->",
            q3_ranking.key_text,
        )
        print("    measured L0:", {run: round(row["L0"], 1) for run, row in q3_rows.items()})
        assert q3_ranking.key_text == quiz.questions["Q3"].key_text, "Q3 key has drifted"
        ax_q3.bar(
            ["A SAE", "B transcoder", "C skip"],
            [100 * v for v in q3_values.values()],
            color=[utils.COLORS[k] for k in ("sae", "transcoder", "skip")],
        )

        layer2_train = collect_mlp_activations(gpt2, train_tokens, 2)
        layer2_eval = collect_mlp_activations(gpt2, eval_tokens, 2)
        layer2_tc = train_dictionary("transcoder", layer2_train, k=32, steps=TRAIN_STEPS)
        q4_row = utils.evaluate_dictionary(
            gpt2, 2, layer2_tc, "transcoder", eval_tokens, layer2_eval, layer2_train.y.mean(dim=0), splice_mlp
        )
        q4 = q4_row["loss recovered"]
        print(
            f"Q4: layer-2 transcoder, k=32: loss recovered {q4:.3f} (L0 {q4_row['L0']:.1f}); "
            f"layer 8 was {rows['transcoder']['loss recovered']:.3f}"
        )
        assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
        ax_q4.bar(["layer 2", "layer 8"], [100 * q4, 100 * rows["transcoder"]["loss recovered"]], color="#c1121f")

        q5 = utils.skip_share(dictionaries["skip"], eval_data)
        print(f"Q5: share of the skip transcoder's output variance carried by x @ W_skip alone: {q5:.3f}")
        assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
        ax_q5.bar(["skip path\nalone"], [q5], color="#2d6a4f")
    ax_q3.set(title="Q3: loss recovered at k=16 (%)")
    ax_q4.set(title="Q4: plain transcoder, loss recovered (%)")
    ax_q5.set(title="Q5: share of output variance", ylim=(0, 1))
    print("The written key matches these runs.")
    plt.show()

# %%

if MAIN:
    suspect_feature = organism.feature_names.index("red_square")  # change me
    corrupted_edges = tuple(
        edge
        for edge in graph.edges
        if not (edge.source_type == "bias" and edge.target_type == "feature" and edge.target_id == suspect_feature)
    )
    incoming = t.zeros(n_features)
    outgoing = t.zeros(n_features)
    for edge in corrupted_edges:
        if edge.target_type == "feature":
            incoming[edge.target_id] += edge.weight
        elif edge.source_type == "feature" and edge.target_type == "score":
            outgoing[edge.source_id] += edge.weight
    residual = (incoming - outgoing).abs()
    anomaly = int(residual.argmax())
    print("largest residual:", organism.feature_names[anomaly], round(float(residual[anomaly]), 5))
    print("conservation score:", edge_conservation_score(corrupted_edges, n_features))

# %%

@t.no_grad()
def greater_than_probability(model, prompt: str, hooks=()) -> float:
    """Probability that the next two-digit year token is above the start year, among the 100 such tokens."""
    start = int(prompt.split("year ")[1][:4][2:])
    logits = model.run_with_hooks(model.to_tokens(prompt), fwd_hooks=list(hooks))[0, -1]
    two_digit = logits[[model.to_single_token(f"{n:02d}") for n in range(100)]].softmax(-1)
    return float(two_digit[start + 1 :].sum())


if MAIN:
    if RUN_GPT2:
        prompt = "The war lasted from the year 1732 to the year 17"
        saved = {}
        keep_input = (f"blocks.{LAYER}.ln2.hook_normalized", lambda act, hook: saved.update(x=act))
        replace = (
            f"blocks.{LAYER}.hook_mlp_out",
            lambda act, hook: t.cat([act[:, :1], released_layer8(saved["x"][:, 1:]).reconstruction], dim=1),
        )
        average = (
            f"blocks.{LAYER}.hook_mlp_out",
            lambda act, hook: t.cat([act[:, :1], mean_mlp_output.expand(1, act.shape[1] - 1, -1)], dim=1),
        )
        print("P(year > 32), model            :", round(greater_than_probability(gpt2, prompt), 3))
        print(
            "P(year > 32), MLP 8 -> released :", round(greater_than_probability(gpt2, prompt, [keep_input, replace]), 3)
        )
        print("P(year > 32), MLP 8 -> average  :", round(greater_than_probability(gpt2, prompt, [average]), 3))

# %%
