"""Plumbing for [6.4] Transcoders: loading models and text, looking up places in the text, printing and plotting."""

from __future__ import annotations

from collections import namedtuple

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from part1_sae_variants.utils import GPT2_REVISION, load_pile_tokens

TRANSCODER_REPO = "jacobdunefsky/gpt2small-transcoders"
TRANSCODER_REVISION = "8f254a3a8cda641cb078137415b6b9503e10fc6b"
BLUE, ORANGE, AQUA, INK, GREY, SOFT = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#8a8a8a", "#5e5e5e"

ReleasedTranscoder = namedtuple("ReleasedTranscoder", ["W_enc", "b_enc", "W_dec", "b_dec"])

# --- models and text ------------------------------------------------------------------------------------------------


def load_gpt2(device):
    """GPT-2 Small as a HookedTransformer, and its tokenizer. Weights are frozen."""
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
    weights = AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION)
    model = HookedTransformer.from_pretrained("gpt2-small", hf_model=weights, tokenizer=tokenizer, device=device)
    return model.requires_grad_(False), tokenizer


def load_released_transcoder(layer, device="cpu"):
    """One layer's MLP transcoder from the released GPT-2 Small set (Dunefsky et al., 2024)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(TRANSCODER_REPO, f"gpt2-small-dun-chl-mlp-tc{layer}/sae.safetensors", revision=TRANSCODER_REVISION)
    weights = load_file(path, device=str(device))
    return ReleasedTranscoder(*(weights[name] for name in ReleasedTranscoder._fields))


def load_text(tokenizer, n_passages, skip=0):
    """`n_passages` passages of 127 tokens from the Pile, each after a start token. Shape (n_passages, 128)."""
    return load_pile_tokens(tokenizer, n_passages, skip=skip)


@t.no_grad()
def mlp_inputs_outputs(model, layer, tokens, batch_size=32):
    """The MLP's input and output at every word but the first, in batches. Yields two tensors (words, 768)."""
    names = [f"blocks.{layer}.ln2.hook_normalized", f"blocks.{layer}.hook_mlp_out"]
    for batch in tokens.split(batch_size):
        _, cache = model.run_with_cache(batch, names_filter=names, stop_at_layer=layer + 1)
        yield tuple(cache[name][:, 1:].flatten(0, 1) for name in names)


def neuron_acts(model, layer, x):
    mlp = model.blocks[layer].mlp
    return F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")


@t.no_grad()
def mlp_averages(model, layer, tokens):
    """Average activation of every neuron and average output of the whole MLP over ordinary text."""
    acts, out, words = 0, 0, 0
    for x, y in mlp_inputs_outputs(model, layer, tokens):
        acts, out, words = acts + neuron_acts(model, layer, x).sum(0), out + y.sum(0), words + len(x)
    return acts / words, out / words


@t.no_grad()
def firing_rate(model, layer, transcoder, tokens):
    """Share of the words at which each feature is on."""
    on, words = 0, 0
    for x, _ in mlp_inputs_outputs(model, layer, tokens, batch_size=8):
        on, words = on + (x @ transcoder.W_enc + transcoder.b_enc > 0).float().sum(0), words + len(x)
    return on / words


# --- places in the text ---------------------------------------------------------------------------------------------

# (passage, position) in the 400 passages from number 6,000 on. Among the 2% of places where averaging MLP 8 changes
# GPT-2's prediction most, these are the 20 where feature 13651 is the loudest one.
PASSAGES = 6000
LICENCE_PLACES = [(98, 37), (126, 43), (167, 26), (167, 27), (198, 17), (198, 32), (198, 61), (198, 65), (207, 75), (207, 76)]
LICENCE_PLACES += [(224, 36), (224, 45), (256, 122), (295, 19), (295, 24), (295, 32), (311, 14), (347, 38), (347, 99), (395, 35)]


def licence_places(tokenizer):
    """The 20 texts, each cut off at its place."""
    passages = load_text(tokenizer, 400, skip=PASSAGES)
    return [passages[passage, : position + 1] for passage, position in LICENCE_PLACES]


def licence_line(tokenizer):
    return load_text(tokenizer, 1, skip=PASSAGES + 295)[0, :33]


def extent_line(tokenizer):
    return load_text(tokenizer, 1, skip=PASSAGES + 9)[0, :66]


def print_next_words(tokenizer, names, probs, k=4):
    """The k likeliest next words, one line for each row of `probs`."""
    for name, row in zip(names, probs):
        top = row.topk(k)
        words = "   ".join(f"{tokenizer.decode([i])!r} {p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"{name:<14}{words}")


def print_places(tokenizer, rows):
    """`rows` holds (tokens, best word, its four probabilities) for each place."""
    print(f"{'text up to here':<44}{'best next word':<16}{'real':>6}{'average':>9}{'feature':>9}{'neuron':>8}")
    for tokens, best, (real, average, feature, neuron) in rows:
        text = tokenizer.decode(tokens[1:].tolist()).replace("\n", " ")[-40:]
        print(f"{text:<44}{tokenizer.decode([best])!r:<16}{real:6.2f}{average:9.2f}{feature:9.2f}{neuron:8.2f}")


# --- matching -------------------------------------------------------------------------------------------------------


def make_up_neurons(read, write, seed=0):
    """In every dimension, shuffle the numbers among the neurons, the same way for reading and writing."""
    generator = t.Generator().manual_seed(seed)
    order = t.stack([t.randperm(len(read), generator=generator) for _ in range(read.shape[1])], dim=1).to(read.device)
    return read.gather(0, order), write.gather(0, order)


def plot_knots(views, marks, title=None):
    """One panel per view: (what the dots are, match, match with made-up neurons). `marks` names single dots."""
    fig, axes = plt.subplots(1, len(views), figsize=(6.7 * len(views) + 0.3, 7.3), sharey=True, squeeze=False)
    for ax, (label, real, control), named, color in zip(axes[0], views, marks, (BLUE, ORANGE)):
        size = 5 if len(real[0]) > 5000 else 9
        for (_, reading, writing), c, alpha in ((control, GREY, 0.22), (real, color, 0.35)):
            ax.scatter(reading.cpu(), writing.cpu(), s=size, color=c, alpha=alpha, lw=0, rasterized=True)
        ax.plot([0.7, 0.7, 1.04], [1.04, 0.7, 0.7], color=INK, lw=1, ls=":")
        share, share_control = (float((t.minimum(m[1], m[2]) > 0.7).float().mean()) for m in (real, control))
        ax.text(0.66, 1.0, f"{100 * share:.0f}%", fontsize=28, weight="bold", ha="right", va="top")
        ax.text(0.66, 0.88, "above both dotted lines", fontsize=11, ha="right", va="top")
        ax.text(0.16, -0.02, f"made-up neurons (control): {100 * share_control:.0f}%", fontsize=10, color=SOFT, va="center")
        for (name, i), (dx, dy) in zip(named.items(), ((-0.2, -0.42), (-0.22, 0.3))):
            spot = float(real[1][i]), float(real[2][i])
            ax.scatter(*[[v] for v in spot], s=110, facecolor="none", edgecolor=INK, lw=1.8, zorder=5)
            line = dict(arrowstyle="-", color=INK, lw=1, shrinkB=6)
            ax.annotate(name, spot, (spot[0] + dx, spot[1] + dy), fontsize=11, weight="bold", arrowprops=line)
        ax.set(xlim=(-0.05, 1.04), ylim=(-0.05, 1.04), xlabel="Do they read the same thing? (cosine)")
        ax.set_aspect("equal")
        ax.set_title(f"{len(real[0]):,} {label}", loc="left", fontsize=12, weight="bold")
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Do they write the same thing? (cosine)")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    return fig


@t.no_grad()
def neuron_habits(model, layer, tokens):
    """For every neuron: the share of words at which it's on, and the mean length of what it writes when it's on."""
    on, strength, words = 0, 0, 0
    for x, _ in mlp_inputs_outputs(model, layer, tokens):
        acts = neuron_acts(model, layer, x).clamp_min(0)
        on, strength, words = on + (acts > 0).float().sum(0), strength + acts.sum(0), words + len(x)
    return on / words, strength / on.clamp_min(1) * model.blocks[layer].mlp.W_out.norm(dim=-1)


def print_habits(how_often, how_strong, has_twin):
    """Share of neurons with a twin, for thirds of how often (rows) and how strong (columns)."""
    third = [(v.argsort().argsort() * 3) // len(v) for v in (how_often, how_strong)]
    print(f"{'neurons with a twin':<22}" + "".join(f"{name:>16}" for name in ("weak", "medium", "strong")))
    for row, name in enumerate(("rarely on", "sometimes on", "often on")):
        cells = [(third[0] == row) & (third[1] == column) for column in range(3)]
        shares = [f"{100 * float(has_twin[cell].float().mean()):.0f}% of {int(cell.sum())}" for cell in cells]
        print(f"{name:<22}" + "".join(f"{share:>16}" for share in shares))
