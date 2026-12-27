"""Plumbing for 18.1: the shapes dataset, the Backpack-GPT2 loader, the calculator network and plotting.

The methods the lesson teaches (concept bottlenecks, sense edits, interchange training) are in the notebook.
"""

import math
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import nn

BLUE = "#2F5FA8"
RED = "#B43A32"
TEAL = "#167D8D"
GOLD = "#D39A2C"
GREY = "#8A929C"
PURPLE = "#7A3F8F"

SHAPES = ("circle", "square", "triangle")
CONCEPT_NAMES = ("round", "red", "large")


def set_plot_style() -> None:
    """The matplotlib defaults every figure in this lesson uses."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )


# ---------------------------------------------------------------------------------------------
# Part 1: the shapes dataset
# ---------------------------------------------------------------------------------------------
class ShapesData(NamedTuple):
    """images (n, 3, 32, 32); concepts (n, 3) = round, red, large as 0/1 floats; labels (n,) 0/1; shapes (n,) 0, 1, 2."""

    images: t.Tensor
    concepts: t.Tensor
    labels: t.Tensor
    shapes: t.Tensor


def verdict_from_attributes(shape: int, red: int, large: int) -> int:
    """The labelling rule: approve (1) a shape unless it is a triangle, and only if it is red or large."""
    return int(shape != 2 and (red == 1 or large == 1))


def _draw(shape: int, red: bool, large: bool, rng: np.random.Generator, size: int = 32) -> np.ndarray:
    radius = rng.uniform(11, 13) if large else rng.uniform(7, 9)
    cy, cx = rng.uniform(radius + 1, size - radius - 1, size=2)
    yy, xx = np.mgrid[:size, :size]
    dy, dx = yy - cy, xx - cx
    if shape == 0:
        mask = dy**2 + dx**2 <= (radius * 0.62) ** 2
    elif shape == 1:
        mask = (abs(dy) <= radius * 0.5) & (abs(dx) <= radius * 0.5)
    else:
        mask = (dy <= radius * 0.5) & (dy >= -radius * 0.5) & (abs(dx) <= (dy + radius * 0.5) * 0.5)
    colour = np.array((1.0, 0.15, 0.15) if red else (0.15, 0.15, 1.0), dtype=np.float32)
    image = mask * colour[:, None, None]
    return (image + rng.normal(0, 0.15, image.shape)).astype(np.float32)


def make_shapes(num_images: int, seed: int) -> ShapesData:
    """Draw `num_images` noisy 32x32 images of a red or blue, small or large circle, square or triangle."""
    rng = np.random.default_rng(seed)
    shapes = rng.integers(0, 3, num_images)
    red = rng.integers(0, 2, num_images)
    large = rng.integers(0, 2, num_images)
    images = np.stack([_draw(int(s), bool(r), bool(g), rng) for s, r, g in zip(shapes, red, large)])
    concepts = np.stack([shapes == 0, red == 1, large == 1], axis=1).astype(np.float32)
    labels = [verdict_from_attributes(int(s), int(r), int(g)) for s, r, g in zip(shapes, red, large)]
    return ShapesData(t.tensor(images), t.tensor(concepts), t.tensor(labels), t.tensor(shapes))


def make_cbm_encoder() -> nn.Module:
    """A small CNN from a 3x32x32 image to three concept logits."""
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(32, 3),
    )  # fmt: skip


def fit_minibatch(parameters, loss_fn, num_examples: int, *, epochs: int, batch_size: int, lr: float, device) -> None:
    """Adam over shuffled minibatches: `loss_fn(batch_indices)` returns the scalar loss to minimise."""
    optimizer = t.optim.Adam(list(parameters), lr=lr)
    for _ in range(epochs):
        order = t.randperm(num_examples, device=device)
        for start in range(0, num_examples, batch_size):
            optimizer.zero_grad()
            loss_fn(order[start : start + batch_size]).backward()
            optimizer.step()


def plot_shapes(data: ShapesData, count: int = 12, path: str | None = None) -> plt.Figure:
    """A grid of images, each titled with its shape, its concepts and the verdict."""
    columns = 6
    data = ShapesData(*(x.cpu() for x in data))
    fig, axes = plt.subplots(count // columns, columns, figsize=(columns * 2.1, count // columns * 3.1))
    for i, ax in enumerate(axes.flat):
        ax.imshow(data.images[i].permute(1, 2, 0).clamp(0, 1).numpy())
        c = data.concepts[i].int().tolist()
        ax.set_title(f"{SHAPES[int(data.shapes[i])]}\nround={c[0]} red={c[1]} large={c[2]}\n{'approve' if data.labels[i] else 'reject'}", fontsize=7)
        ax.axis("off")
    fig.suptitle("The shapes dataset: three annotated concepts, and a verdict that also depends on the unannotated triangle/square split", y=1.0)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------------------------
# Part 2: Backpack-GPT2
# ---------------------------------------------------------------------------------------------
BACKPACK_REPO = "stanfordnlp/backpack-gpt2"
BACKPACK_REVISION = "cc87d277781d72a19a7317ca489e4ad022896af8"


class _Mlp(nn.Module):
    def __init__(self, embed: int, inner: int, out: int):
        from transformers.pytorch_utils import Conv1D

        super().__init__()
        self.c_fc, self.c_proj = Conv1D(inner, embed), Conv1D(out, inner)

    def forward(self, x):
        return self.c_proj(nn.functional.gelu(self.c_fc(x), approximate="tanh"))


class _NoMixBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(d, eps=1e-5), nn.LayerNorm(d, eps=1e-5)
        self.mlp = _Mlp(d, 4 * d, d)

    def forward(self, hidden, residual):
        residual = hidden + residual
        residual = self.mlp(self.ln_1(residual)) + residual
        return self.ln_2(residual)


class SenseNetwork(nn.Module):
    """Maps each token's embedding, on its own, to `num_senses` vectors: no other token is involved."""

    def __init__(self, d: int, num_senses: int):
        super().__init__()
        self.num_senses, self.d = num_senses, d
        self.block, self.ln = _NoMixBlock(d), nn.LayerNorm(d, eps=1e-5)
        self.final_mlp = _Mlp(d, 4 * d, d * num_senses)

    def forward(self, embeddings):
        out = self.final_mlp(self.block(self.ln(embeddings), embeddings))
        batch, length, _ = out.shape
        return out.reshape(batch, length, self.num_senses, self.d).transpose(1, 2)  # (batch, sense, position, d)


class WeightNetwork(nn.Module):
    """Causal attention-like weights, one (position x position) matrix per sense, from a GPT-2 transformer's output."""

    def __init__(self, d: int, num_senses: int):
        super().__init__()
        self.num_senses, self.per_sense = num_senses, d // num_senses
        self.c_attn = nn.Linear(d, 2 * d)

    def forward(self, hidden):
        batch, length, _ = hidden.shape
        q, k = self.c_attn(hidden).reshape(batch, length, 2, self.num_senses, self.per_sense).unbind(2)
        scores = t.einsum("bthd,bshd->bhts", q, k / math.sqrt(self.per_sense))
        scores = scores + t.triu(t.full((length, length), -10000.0, device=hidden.device), 1)
        return t.softmax(scores, dim=-1)  # (batch, sense, query position, key position)


class BackpackGPT2(nn.Module):
    """stanfordnlp/backpack-gpt2 rebuilt on the library's GPT2Model, so it loads under any transformers version.

    `senses(ids)` is (batch, 16, position, 768) and `contextualization(ids)` is (batch, 16, position, position).
    The Backpack's hidden state is the contextualization-weighted sum of the senses (which you will write), and
    `lm_head` reads it out to vocabulary logits.
    """

    def __init__(self):
        from transformers import GPT2Config, GPT2Model

        super().__init__()
        config = GPT2Config(
            vocab_size=50264, n_positions=512, n_embd=768, n_layer=12, n_head=12,
            scale_attn_by_inverse_layer_idx=True, activation_function="gelu_new",
        )  # fmt: skip
        self.gpt2_model = GPT2Model(config)
        self.sense_network = SenseNetwork(768, 16)
        self.sense_weight_net = WeightNetwork(768, 16)
        self.lm_head = nn.Linear(768, 50264, bias=False)
        self.lm_head.weight = self.gpt2_model.wte.weight

    def senses(self, ids: t.Tensor) -> t.Tensor:
        return self.sense_network(self.gpt2_model.wte(ids))

    def contextualization(self, ids: t.Tensor) -> t.Tensor:
        return self.sense_weight_net(self.gpt2_model(ids).last_hidden_state)


def load_backpack(device) -> BackpackGPT2:
    """Download the pinned stanfordnlp/backpack-gpt2 checkpoint (about 0.7 GB, once) and load it into `BackpackGPT2`."""
    from huggingface_hub import hf_hub_download

    state = t.load(hf_hub_download(BACKPACK_REPO, "pytorch_model.bin", revision=BACKPACK_REVISION), map_location="cpu")
    renamed = {}
    for key, value in state.items():
        key = key if key.startswith("lm_head") else key.removeprefix("backpack.")
        if key.startswith(("word_embeddings", "position_embeddings")) or key.endswith((".attn.bias", ".attn.masked_bias")):
            continue
        renamed[key] = value
    model = BackpackGPT2()
    model.load_state_dict(renamed)
    return model.to(device).eval().requires_grad_(False)


def lm_loss(logits: t.Tensor, ids: t.Tensor) -> t.Tensor:
    """Mean next-token cross-entropy of a (1, position, vocab) logits tensor against its (1, position) input ids."""
    return nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:])


# ---------------------------------------------------------------------------------------------
# Part 3: the calculator network
# ---------------------------------------------------------------------------------------------
class CalculatorMLP(nn.Module):
    """A one-hidden-layer MLP on a pair (a, b) of numbers from 0 to 9, trained to output 2a + b.

    `hidden(x)` is the 32-unit layer that interchange interventions act on; `readout(h)` turns it into the answer.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        self.first, self.second = nn.Linear(2, width), nn.Linear(width, 1)

    def hidden(self, x: t.Tensor) -> t.Tensor:
        return nn.functional.gelu(self.first(x / 9))

    def readout(self, h: t.Tensor) -> t.Tensor:
        return self.second(h)[:, 0] * 9

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.readout(self.hidden(x))


def calculator_split(seed: int = 0) -> tuple[t.Tensor, t.Tensor]:
    """All 100 pairs (a, b) from 0..9, split into 70 for training and 30 held out."""
    a, b = t.meshgrid(t.arange(10), t.arange(10), indexing="ij")
    pairs = t.stack([a.flatten(), b.flatten()], dim=1).float()
    order = t.randperm(len(pairs), generator=t.Generator().manual_seed(seed))
    return pairs[order[:70]], pairs[order[70:]]


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------
def plot_cbm_results(results: dict, path: str | None = None) -> plt.Figure:
    """Natural accuracy, accuracy under true-concept intervention and the leakage probe, for each CBM (mean, std over seeds).

    `results[name]` holds lists "natural", "intervened", "probe" and "random" (accuracy with random concept values).
    """
    names = list(results)
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x, width = np.arange(len(names)), 0.2
    for offset, (key, label, colour) in enumerate(
        (("natural", "natural accuracy", TEAL), ("intervened", "true concepts put in", GOLD), ("probe", "leakage probe (shape from other concepts)", RED), ("random", "random concept values (control)", GREY))
    ):
        values = np.array([results[name][key] for name in names])
        ax.bar(x + (offset - 1.5) * width, values.mean(1), width, yerr=values.std(1), color=colour, label=label, capsize=2)
    ax.axhline(1 / 3, color=RED, linestyle=":", linewidth=1, label="probe chance (1/3)")
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("accuracy")
    ax.set_title("Does intervening on a concept do what its name says?")
    ax.legend(frameon=False, fontsize=7, ncols=2, loc="upper right")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def plot_sense_scan(gap_change: np.ndarray, loss_change: np.ndarray, chosen: int, path: str | None = None) -> plt.Figure:
    """For each of the 16 senses: what zeroing it does to the she-vs-he gap (x) and to unrelated text's loss (y)."""
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    others = [k for k in range(len(gap_change)) if k != chosen]
    ax.scatter(gap_change[others], loss_change[others], color=GREY, label="the other 15 senses (control)")
    ax.scatter([gap_change[chosen]], [loss_change[chosen]], color=RED, s=90, zorder=3, label=f"sense {chosen}")
    # Label the selected edit, the largest loss increase, and the strongest shift in the opposite direction.
    other_extreme = np.argmax(gap_change) if gap_change[chosen] < 0 else np.argmin(gap_change)
    for k in {chosen, np.argmax(loss_change), other_extreme}:
        ax.annotate(str(k), (gap_change[k], loss_change[k]), textcoords="offset points", xytext=(5, 3), fontsize=8)
    ax.axhline(0, color=GREY, linewidth=0.6)
    ax.margins(x=0.08, y=0.10)
    ax.axvline(0, color=GREY, linewidth=0.6)
    ax.set_xlabel("mean change in she-minus-he logit gap (5 prompts)")
    ax.set_ylabel("mean loss change (6 nurse sentences, nats)")
    ax.set_title("Zeroing one sense of ' nurse'")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def plot_iia(results: dict, copy_base: float, path: str | None = None) -> plt.Figure:
    """Interchange accuracy on held-out pairs for each training scheme and subspace (mean and std over seeds)."""
    names = list(results)
    values = np.array([results[name] for name in names])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(names, values.mean(1), yerr=values.std(1), color=[TEAL, GREY, GOLD][: len(names)], capsize=3)
    for i, row in enumerate(values):
        ax.scatter(i + np.linspace(-0.15, 0.15, len(row)), row, color="black", s=12, zorder=3, label="one seed" if i == 0 else None)
    ax.axhline(copy_base, color=PURPLE, linestyle="--", linewidth=1.2, label="copy the correct base answer")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("interchange accuracy (held-out pairs)")
    ax.set_title("Is the subspace the variable it was trained to be?")
    plt.setp(ax.get_xticklabels(), fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def plot_signature(cbm: dict, gap_change: np.ndarray, loss_change: np.ndarray, chosen: int, iia: dict, copy_base: float, path: str | None = None) -> plt.Figure:
    """The lesson's three panels side by side: concept bottlenecks, the Backpack sense edit and interchange training."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    names = list(cbm)
    x, width = np.arange(len(names)), 0.2
    for offset, (key, label, colour) in enumerate((("natural", "natural accuracy", TEAL), ("intervened", "true concepts put in", GOLD), ("probe", "leakage probe", RED), ("random", "random concepts (control)", GREY))):
        values = np.array([cbm[name][key] for name in names])
        axes[0].bar(x + (offset - 1.5) * width, values.mean(1), width, yerr=values.std(1), color=colour, label=label, capsize=2)
    axes[0].axhline(1 / 3, color=RED, linestyle=":", linewidth=1, label="probe chance (1/3)")
    axes[0].set_xticks(x, [n.replace(", ", "\n") for n in names], fontsize=7)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Concept bottlenecks: intervene")
    axes[0].legend(frameon=False, fontsize=6, loc="upper right", ncols=2)
    others = [k for k in range(len(gap_change)) if k != chosen]
    axes[1].scatter(gap_change[others], loss_change[others], color=GREY, label="the other 15 senses (control)")
    axes[1].scatter([gap_change[chosen]], [loss_change[chosen]], color=RED, s=90, zorder=3, label=f"sense {chosen}")
    axes[1].set_xlabel("mean change in she-minus-he gap (5 prompts)")
    axes[1].set_ylabel("loss change (6 nurse sentences, nats)")
    axes[1].set_title("Backpack: zero one sense of ' nurse'")
    axes[1].legend(frameon=False, fontsize=7)
    values = np.array([iia[name] for name in iia])
    axes[2].bar(list(iia), values.mean(1), yerr=values.std(1), color=[TEAL, GREY, GOLD][: len(iia)], capsize=3)
    axes[2].axhline(copy_base, color=PURPLE, linestyle="--", linewidth=1.2, label="copy the correct base answer")
    axes[2].legend(frameon=False, fontsize=8, loc="upper right")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("interchange accuracy")
    axes[2].set_title("IIT: interchange the subspace")
    plt.setp(axes[2].get_xticklabels(), fontsize=7)
    fig.suptitle("Does intervening on the named variable do what the name says?", fontweight="bold")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def plot_quiz_runs(panels: dict[str, dict[str, float]], ylabels: dict[str, str], path: str | None = None) -> plt.Figure:
    """One small bar panel per quiz question: `panels[title]` maps each run's label to its value."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.8))
    for ax, (title, runs) in zip(axes, panels.items()):
        ax.bar(range(len(runs)), list(runs.values()), color=[TEAL, GOLD, RED, GREY, PURPLE][: len(runs)])
        if title.startswith("Q5"):
            ax.axhline(0, color=GREY, linewidth=0.7)
            ax.margins(y=0.15)
        else:
            ax.set_ylim(0, 1.12)
        ax.bar_label(ax.containers[0], fmt="%.3f", padding=3, fontsize=8)
        ax.set_xticks(range(len(runs)), [k.replace(" ", "\n", 1) for k in runs], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabels[title], fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig
