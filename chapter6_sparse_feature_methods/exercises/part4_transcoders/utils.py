"""Plumbing for [6.4] Transcoders and Attribution Graphs: loading released transcoders, evaluation, plots.

The methods the lesson teaches (the transcoder, its loss, the loss-recovered splice, virtual weights) are the learner's
own code in the notebook. Everything here is bookkeeping around them.
"""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

TranscoderStep = namedtuple("TranscoderStep", ["reconstruction", "acts", "pre_acts"])

COLORS = {"sae": "#2a6f97", "transcoder": "#c1121f", "skip": "#2d6a4f"}
LABELS = {"sae": "SAE on the MLP output", "transcoder": "transcoder", "skip": "skip transcoder"}


class ReleasedTranscoder:
    """A released ReLU transcoder: `W_enc (d_in, features)`, `b_enc`, `W_dec (features, d_out)`, `b_dec`."""

    def __init__(self, weights: Mapping[str, t.Tensor]):
        self.W_enc, self.b_enc = weights["W_enc"], weights["b_enc"]
        self.W_dec, self.b_dec = weights["W_dec"], weights["b_dec"]

    def __call__(self, x: t.Tensor) -> TranscoderStep:
        pre_acts = x @ self.W_enc + self.b_enc
        acts = F.relu(pre_acts)
        return TranscoderStep(acts @ self.W_dec + self.b_dec, acts, pre_acts)


def load_released_transcoder(layer: int, repo: str, revision: str, device: str = "cpu") -> ReleasedTranscoder:
    """Download one layer's MLP transcoder from the released GPT-2 Small set (pinned by `revision`)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(repo, f"gpt2-small-dun-chl-mlp-tc{layer}/sae.safetensors", revision=revision)
    return ReleasedTranscoder(load_file(path, device=device))


@t.no_grad()
def evaluate_dictionary(
    model, layer, dictionary, kind, eval_tokens, eval_data, mean_output, splice, chunk: int = 4096
) -> dict:
    """L0, variance unexplained, dead features and loss recovered of one dictionary on held-out text."""
    reads = eval_data.y if kind == "sae" else eval_data.x
    unexplained, active, ever_active = 0.0, 0.0, None
    for start in range(0, reads.shape[0], chunk):
        step = dictionary(reads[start : start + chunk])
        unexplained += (step.reconstruction - eval_data.y[start : start + chunk]).pow(2).sum().item()
        active += (step.acts > 0).float().sum().item()
        seen = (step.acts > 0).any(dim=0)
        ever_active = seen if ever_active is None else ever_active | seen
    total = (eval_data.y - eval_data.y.mean(dim=0)).pow(2).sum().item()
    spliced = splice(
        model, layer, dictionary, eval_tokens, reads="output" if kind == "sae" else "input", ablate_to=mean_output
    )
    return {
        "L0": active / reads.shape[0],
        "variance unexplained": unexplained / total,
        "dead features": 1.0 - ever_active.float().mean().item(),
        "loss recovered": spliced.recovered,
        "loss with dictionary": spliced.spliced,
    }


@t.no_grad()
def skip_share(skip_transcoder, eval_data, chunk: int = 4096) -> float:
    """Share of the skip transcoder's output variance that its linear skip path `x @ W_skip` carries on its own."""
    skip_part, full = [], []
    for start in range(0, eval_data.x.shape[0], chunk):
        x = eval_data.x[start : start + chunk]
        skip_part.append(x @ skip_transcoder.W_skip)
        full.append(skip_transcoder(x).reconstruction)
    skip_part, full = t.cat(skip_part), t.cat(full)
    return ((skip_part - skip_part.mean(dim=0)).pow(2).sum() / (full - full.mean(dim=0)).pow(2).sum()).item()


def plot_loss_recovered(results: Mapping[tuple[str, int], dict], released: dict):
    """Loss recovered and variance unexplained against L0, with the clean and MLP-ablated ends of the scale."""
    fig, (ax_loss, ax_var) = plt.subplots(1, 2, figsize=(13, 4.8))
    for kind in ("sae", "transcoder", "skip"):
        points = sorted((row for (name, _), row in results.items() if name == kind), key=lambda row: row["L0"])
        l0 = [row["L0"] for row in points]
        ax_loss.plot(
            l0, [100 * row["loss recovered"] for row in points], "o-", color=COLORS[kind], label=LABELS[kind], lw=2
        )
        ax_var.plot(
            l0, [row["variance unexplained"] for row in points], "o-", color=COLORS[kind], label=LABELS[kind], lw=2
        )
    ax_loss.scatter(
        [released["L0"]],
        [100 * released["loss recovered"]],
        marker="*",
        s=220,
        facecolor="none",
        edgecolor="black",
        label="released transcoder (24,576 features)",
        zorder=5,
    )
    ax_var.scatter(
        [released["L0"]],
        [released["variance unexplained"]],
        marker="*",
        s=220,
        facecolor="none",
        edgecolor="black",
        zorder=5,
    )
    ax_loss.axhline(100, color="grey", ls="--", label="untouched model (100%)")
    ax_loss.axhline(0, color="grey", ls=":", label="MLP replaced by its average (0%)")
    ax_loss.set(
        title="Loss recovered at GPT-2 layer 8",
        xlabel="active features per token (L0, held-out)",
        ylabel="loss recovered (%)",
    )
    ax_loss.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.06))
    ax_var.axhline(1.0, color="grey", ls=":")
    ax_var.set(
        title="Variance of the MLP output left unexplained",
        xlabel="active features per token (L0, held-out)",
        ylabel="fraction unexplained",
    )
    fig.tight_layout()
    return fig


def summarise_checks(checks: Sequence[Mapping[str, t.Tensor]]) -> dict[str, float]:
    """Mean rank correlation of prediction with measurement over prompts, for the weights and the control."""

    def rank_correlation(a: t.Tensor, b: t.Tensor) -> float:
        return float(spearmanr(a.cpu().numpy(), b.cpu().numpy()).statistic)

    pearson = [float(pearsonr(c["predicted"].cpu().numpy(), c["measured"].cpu().numpy()).statistic) for c in checks]
    spearman = [rank_correlation(c["predicted"], c["measured"]) for c in checks]
    shuffled = [rank_correlation(c["shuffled"], c["measured"]) for c in checks]

    def top(scores):
        return float(np.mean([int(c["measured"].argmax() in scores(c).topk(5).indices) for c in checks]))

    return {
        "n_sources": float(np.mean([len(c["measured"]) for c in checks])),
        "spearman": float(np.mean(spearman)),
        "spearman_shuffled": float(np.mean(shuffled)),
        "pearson": float(np.mean(pearson)),
        "top5_hit": top(lambda c: c["predicted"]),
        "top5_hit_shuffled": top(lambda c: c["shuffled"]),
        "per_prompt": spearman,
        "per_prompt_shuffled": shuffled,
    }


def plot_virtual_weight_check(checks: Sequence[Mapping[str, t.Tensor]]):
    """Predicted against measured effect for every active source feature, and the per-prompt rank correlations."""
    summary = summarise_checks(checks)
    fig, (ax_scatter, ax_rank) = plt.subplots(1, 2, figsize=(13, 4.8), width_ratios=[1.3, 1])
    for key, color, label in (
        ("shuffled", "#9aa5b1", "shuffled decoder rows (control)"),
        ("predicted", "#c1121f", "virtual weights"),
    ):
        scale = [c["measured"].abs().max().item() for c in checks]
        xs = np.concatenate([c[key].cpu().numpy() / s for c, s in zip(checks, scale)])
        ys = np.concatenate([c["measured"].cpu().numpy() / s for c, s in zip(checks, scale)])
        ax_scatter.scatter(xs, ys, s=7, alpha=0.45, color=color, label=label)
    ax_scatter.axhline(0, color="black", lw=0.5)
    ax_scatter.axvline(0, color="black", lw=0.5)
    ax_scatter.set(
        title="Predicted against measured effect of removing a layer-7 feature",
        xlabel="activation x virtual weight (per prompt, / largest measured)",
        ylabel="measured drop in the layer-8 feature (per prompt, / largest)",
    )
    ax_scatter.legend(frameon=False, fontsize=8)
    rng = np.random.default_rng(0)
    for x, (values, color) in enumerate(
        ((summary["per_prompt"], "#c1121f"), (summary["per_prompt_shuffled"], "#9aa5b1"))
    ):
        ax_rank.scatter(x + rng.uniform(-0.12, 0.12, len(values)), values, color=color, s=30, alpha=0.8)
        ax_rank.hlines(np.mean(values), x - 0.3, x + 0.3, color="black", lw=2)
    ax_rank.set(
        title="Rank correlation per prompt (bar: mean)",
        ylabel="Spearman correlation",
        xlim=(-0.6, 1.6),
        ylim=(-0.6, 1.05),
    )
    ax_rank.set_xticks([0, 1], ["virtual weights", "shuffled decoder rows"])
    ax_rank.axhline(0, color="grey", ls=":")
    fig.tight_layout()
    return fig


@t.no_grad()
def show_top_windows(
    model, tokens: t.Tensor, transcoder, inputs: t.Tensor, feature: int, n: int = 5, context: int = 10
) -> None:
    """Print the `n` text windows where `feature` fires most. `inputs` holds each window's positions 1 on, in order."""
    per_window = tokens.shape[1] - 1
    acts = F.relu(inputs @ transcoder.W_enc[:, feature] + transcoder.b_enc[feature])
    for value, index in zip(*acts.topk(n)):
        window, position = divmod(int(index), per_window)
        position += 1
        pieces = [model.to_string(tokens[window, j : j + 1]) for j in range(max(0, position - context), position + 3)]
        marked = position - max(0, position - context)
        text = "".join(f"[{p}]" if i == marked else p for i, p in enumerate(pieces)).replace("\n", " ")
        print(f"  {value:6.2f}  {text}")
