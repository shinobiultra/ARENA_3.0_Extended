"""Plumbing for [8.5] Causal Scrubbing: model loading, prompts, intervals and plotting. The scrubbing itself lives in the notebook."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from huggingface_hub import hf_hub_download
from torch import Tensor
from transformer_lens import HookedTransformer, HookedTransformerConfig


MODEL_REVISION = "3a3d92c6d6491233925c2649582128538a16843a"


def load_attn_only_2l(device: t.device | str) -> HookedTransformer:
    """The two-layer attention-only model from [1.2] (no layernorm, shortformer positional embeddings)."""
    cfg = HookedTransformerConfig(
        d_model=768, d_head=64, n_heads=12, n_layers=2, n_ctx=2048, d_vocab=50278, attention_dir="causal",
        attn_only=True, tokenizer_name="EleutherAI/gpt-neox-20b", seed=398, normalization_type=None,
        positional_embedding_type="shortformer",
    )
    model = HookedTransformer(cfg)
    weights = hf_hub_download(
        repo_id="callummcdougall/attn_only_2L_half", filename="attn_only_2L_half.pth", revision=MODEL_REVISION
    )
    state = t.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.requires_grad_(False)
    return model


# ---- prompts ----


def repeated_random_tokens(bos: int, batch_shape: tuple[int, ...], half_len: int, generator: t.Generator, device) -> Tensor:
    """Samples from the task distribution: [BOS, s_1..s_n, s_1..s_n] for fresh random tokens s (ids 1000-9999)."""
    s = t.randint(1000, 10000, (*batch_shape, half_len), generator=generator)
    bos_col = t.full((*batch_shape, 1), bos)
    return t.cat([bos_col, s, s], dim=-1).to(device)


@dataclass
class TieParts:
    """The tokens of n tie prompts. Within one prompt all of them are different.

    x, y, a, b, c and spare have shape (n,); shared has shape (n, distance - 1) and gaps (n, 3, gap).
    """

    bos: int
    x: Tensor
    y: Tensor
    a: Tensor
    b: Tensor
    c: Tensor
    spare: Tensor
    shared: Tensor
    gaps: Tensor

    @property
    def distance(self) -> int:
        """How many tokens before A the predecessors X and Y sit (1: right before it)."""
        return self.shared.shape[1] + 1

    def __len__(self) -> int:
        return len(self.a)


def random_tie_parts(n: int, bos: int, generator: t.Generator, device, distance: int = 1, gap: int = 4) -> TieParts:
    """Fresh random tokens (ids 1000-9999) for n tie prompts, all different within a prompt."""
    need = 6 + (distance - 1) + 3 * gap
    ids = (t.multinomial(t.ones(n, 9000), need, generator=generator) + 1000).to(device)
    x, y, a, b, c, spare = ids[:, :6].unbind(-1)
    return TieParts(bos, x, y, a, b, c, spare, shared=ids[:, 6 : 5 + distance], gaps=ids[:, 5 + distance :].reshape(n, 3, gap))


def tie_prompt(parts: TieParts, b_first: bool, ends_with_x: bool) -> Tensor:
    """[BOS, gap, X A B, gap, Y A C, gap, X A], with the two chunks in the other order if not b_first, and Y A at the end if not ends_with_x.

    With distance d > 1, d - 1 shared tokens sit between the predecessor (X or Y) and A in all three places.
    """
    column = lambda ids: ids[:, None]
    chunk_b = t.cat([column(parts.x), parts.shared, column(parts.a), column(parts.b)], dim=1)
    chunk_c = t.cat([column(parts.y), parts.shared, column(parts.a), column(parts.c)], dim=1)
    first, second = (chunk_b, chunk_c) if b_first else (chunk_c, chunk_b)
    ending = t.cat([column(parts.x if ends_with_x else parts.y), parts.shared, column(parts.a)], dim=1)
    bos = t.full_like(column(parts.a), parts.bos)
    return t.cat([bos, parts.gaps[:, 0], first, parts.gaps[:, 1], second, parts.gaps[:, 2], ending], dim=1)


def follower_positions(parts: TieParts, b_first: bool) -> tuple[int, int]:
    """The positions of B and C in the prompts of tie_prompt."""
    gap, chunk = parts.gaps.shape[2], parts.distance + 2
    first = gap + chunk
    second = first + gap + chunk
    return (first, second) if b_first else (second, first)


def tie_labels(parts: TieParts, b_first: bool, ends_with_x: bool) -> list[str]:
    """One short label per position, for the attention plots ("·" for the filler tokens)."""
    gap, shared = ["·"] * parts.gaps.shape[2], ["s"] * (parts.distance - 1)
    chunks = [["X", *shared, "A", "B"], ["Y", *shared, "A", "C"]]
    first, second = chunks if b_first else chunks[::-1]
    return ["BOS", *gap, *first, *gap, *second, *gap, "X" if ends_with_x else "Y", *shared, "A"]


# ---- intervals ----


def bootstrap_ci(statistic, *columns: Tensor, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of statistic(*columns) when whole prompts (rows) are redrawn. The columns stay paired."""
    generator = t.Generator().manual_seed(seed)
    columns = [column.detach().float().cpu() for column in columns]
    size = len(columns[0])
    draws = [float(statistic(*(c[rows] for c in columns))) for rows in t.randint(0, size, (n, size), generator=generator)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


# ---- plots ----


def plot_attention_strips(rows: dict[str, Tensor], labels: list[str], title: str):
    """One strip per row: attention from the last position to every position of one prompt."""
    grid = np.stack([row.detach().cpu().numpy() for row in rows.values()])
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(rows) + 1.7))
    image = ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(0.6, float(grid.max())), aspect="auto")
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            if value >= 0.05:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if value > 0.35 else "black")
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_yticks(range(len(rows)), list(rows), fontsize=9)
    ax.set_xlabel("position attended to")
    ax.set_title(title, fontsize=11)
    fig.colorbar(image, ax=ax, label="attention", fraction=0.025, pad=0.01)
    plt.tight_layout()
    plt.show()


def plot_tie_scatter(preference: Tensor, control: Tensor, title: str):
    """Each prompt twice: preference for B over C when it ends in X A (across) and after one token has changed (up)."""
    preference, control = preference.detach().cpu(), control.detach().cpu()
    limit = 1.08 * float(max(preference.abs().max(), control.abs().max()))
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([-limit, limit], [-limit, limit], color="gray", ls="--", lw=1, label="the change makes no difference")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.scatter(control[0], control[1], s=14, color="tab:gray", alpha=0.6, label="control: another token changed")
    ax.scatter(preference[0], preference[1], s=14, color="tab:blue", alpha=0.8, label="X changed to Y")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("preference for B over C, prompt ends in X A (logits)")
    ax.set_ylabel("the same prompt with one token changed (logits)")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.show()


def plot_stripes(patterns: dict[str, Tensor], half_len: int, title: str) -> None:
    """Attention patterns on a repeated sequence in a two-column grid, with the attention that lands on the induction stripe."""
    fig, axes = plt.subplots((len(patterns) + 1) // 2, 2, figsize=(8.4, 3.8 * ((len(patterns) + 1) // 2)), squeeze=False, layout="constrained")
    second_half = t.arange(half_len + 1, 2 * half_len)
    for ax, (name, pattern) in zip(axes.flat, patterns.items()):
        pattern = pattern.detach().float().cpu()
        on_stripe = pattern[second_half, second_half - half_len + 1].mean().item()
        print(f"{name:<40} attention on the stripe {on_stripe:.2f}, on BOS {pattern[second_half, 0].mean().item():.2f}")
        image = ax.imshow(pattern, cmap="Blues", vmin=0, vmax=1)
        ax.axhline(half_len + 0.5, color="gray", lw=0.7, ls=":")
        ax.set_title(name, fontsize=10)
        ax.set(xlabel="position attended to", ylabel="position attending")
    fig.suptitle(title)
    fig.colorbar(image, ax=axes, shrink=0.6, label="attention")
    plt.show()


def plot_offsets(attention: Tensor, title: str):
    """Heatmap of the layer-0 heads' attention by distance: one row per head, one column per number of tokens back."""
    grid = attention.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    image = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i, j] >= 0.1:
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if grid[i, j] > 0.5 else "black")
    ax.set_xticks(range(grid.shape[1]), ["itself", *[f"{d} back" for d in range(1, grid.shape[1])]], fontsize=8)
    ax.set_yticks(range(grid.shape[0]), [f"0.{h}" for h in range(grid.shape[0])], fontsize=8)
    ax.set_xlabel("token attended to")
    ax.set_ylabel("layer-0 head")
    ax.set_title(title, fontsize=11)
    fig.colorbar(image, ax=ax, label="average attention", fraction=0.04, pad=0.02)
    plt.tight_layout()
    plt.show()


def plot_hypothesis_ladder(results: dict[str, tuple[float, float]], title: str, reference: dict[str, float] | None = None,
                           colours: dict[str, str] | None = None):
    """Horizontal bars of loss recovered (mean ± std over resamples), one per hypothesis, top to bottom."""
    names = list(results)
    means = np.array([results[n][0] for n in names])
    stds = np.array([results[n][1] for n in names])
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(names) + 1.6))
    y = np.arange(len(names))[::-1]
    cols = [(colours or {}).get(n, "tab:blue") for n in names]
    ax.barh(y, means, xerr=stds, color=cols, alpha=0.85, capsize=3)
    for yi, m in zip(y, means):
        ax.text(max(m, 0) + 0.015, yi, f"{m:.2f}", va="center", fontsize=8)
    for name, value in (reference or {}).items():
        ax.axvline(value, ls="--", lw=1, color="gray")
        ax.text(value, len(names) - 0.4, name, fontsize=7, color="gray", ha="center")
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("loss recovered (0 = everything resampled, 1 = the model)")
    ax.set_xlim(min(-0.05, means.min() - 0.05), 1.12)
    ax.set_title(title, pad=14)
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()


def plot_toy_losses(losses: dict[str, float], title: str):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    names = list(losses)
    ax.bar(names, [losses[n] for n in names], color=["tab:gray"] + ["tab:blue"] * (len(names) - 1))
    for i, n in enumerate(names):
        ax.text(i, losses[n], f"{losses[n]:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("mean squared error")
    ax.set_title(title)
    plt.xticks(rotation=15, ha="right", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_distance_curve(rows: dict[int, tuple[float, float, float]], title: str):
    """Tie-break strength (mean, low, high) for each distance of the token that differs."""
    distances = list(rows)
    mean, low, high = np.array([rows[d] for d in distances]).T
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline(0, color="gray", lw=0.8, ls="--", label="a tie (what matching A alone gives)")
    ax.errorbar(distances, mean, yerr=[mean - low, high - mean], marker="o", capsize=4, color="tab:blue", label="the model, 95% interval over prompts")
    for d, value in zip(distances, mean):
        ax.annotate(f"{value:.2f}", (d, value), textcoords="offset points", xytext=(9, 5), fontsize=8)
    ax.set_xticks(distances)
    ax.set_xlabel("how many tokens before A the prompts differ")
    ax.set_ylabel("tie-break strength (logits)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_find_and_choose(points: dict[str, tuple[float, float]], styles: dict[str, dict], title: str):
    """The plane of an induction head's job: how much attention lands on the two followers of A (across) and how it's split (up).

    ``styles[name]`` may set color, marker, size, note (text beside the point), shift (the text's offset in points), hollow, and
    arrow (draw an arrow from the first point to this one).
    """
    fig, ax = plt.subplots(figsize=(8.4, 6))
    ax.fill_between([0, 1], [0, 1], [0, -1], color="tab:blue", alpha=0.05)
    ax.plot([0, 1], [0, 1], color="gray", lw=1)
    ax.plot([0, 1], [0, -1], color="gray", lw=1)
    ax.axhline(0, color="gray", lw=1, ls="--")
    for sign, text in [(1, "all on the right follower"), (-1, "all on the wrong follower")]:
        ax.text(0.8, sign * 0.87, text, rotation=sign * 19.5, fontsize=8, color="gray", ha="center", va="center")
    ax.text(0.99, 0.02, "a tie", fontsize=8, color="gray", ha="right")
    start = next(iter(points.values()))
    for name, (total, difference) in points.items():
        style = {"color": "tab:gray", "marker": "o", "size": 45, "note": None, "shift": (9, 6), "hollow": False, "arrow": False, **styles.get(name, {})}
        face = {"facecolors": "none", "linewidths": 1.8} if style["hollow"] else {"facecolors": style["color"], "alpha": 0.85}
        ax.scatter(total, difference, s=style["size"], edgecolors=style["color"], marker=style["marker"], zorder=4 if style["note"] else 3, **face)
        if style["arrow"]:
            ax.annotate("", (total, difference), start, zorder=2, arrowprops={"arrowstyle": "->", "color": style["color"], "alpha": 0.5, "shrinkA": 9, "shrinkB": 7})
        if style["note"]:
            ax.annotate(style["note"], (total, difference), textcoords="offset points", xytext=style["shift"], fontsize=9, color=style["color"])
    ax.set_xlim(-0.02, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("finds an A: attention on B plus attention on C")
    ax.set_ylabel("chooses between them: right follower minus wrong follower")
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_share_maps(maps: dict[str, Tensor], senders: list[str], title: str):
    """One heatmap per distance: the share of the tie-break each sender carries into the queries and into the keys."""
    fig, axes = plt.subplots(1, len(maps), figsize=(4.3 * len(maps), 5), sharey=True)
    for ax, (name, grid) in zip(np.atleast_1d(axes), maps.items()):
        grid = grid.detach().cpu().numpy()
        image = ax.imshow(grid, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(grid[i, j]) > 0.6 else "black")
        ax.set_xticks([0, 1], ["into the queries", "into the keys"], fontsize=9)
        ax.set_yticks(range(len(senders)), senders, fontsize=8)
        ax.set_title(name, fontsize=10)
    fig.colorbar(image, ax=axes, label="share of the tie-break (0 = none, 1 = all)", fraction=0.04, pad=0.03)
    fig.suptitle(title, fontsize=11)
    plt.show()


def plot_per_position(curves: dict[str, Tensor], positions: list[int], title: str):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, values in curves.items():
        ax.plot(positions, values.detach().cpu().numpy(), marker=".", label=name)
    ax.set_xlabel("position (second half of the sequence)")
    ax.set_ylabel("loss (nats)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
