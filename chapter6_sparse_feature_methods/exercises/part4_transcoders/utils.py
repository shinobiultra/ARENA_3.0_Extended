"""Plumbing for [6.4] Transcoders: loading models and text, looking up places in the text, printing and plotting."""

from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from part1_sae_variants.utils import GPT2_REVISION, load_pile_tokens
from scipy.stats import spearmanr

TRANSCODER_REPO = "jacobdunefsky/gpt2small-transcoders"
TRANSCODER_REVISION = "8f254a3a8cda641cb078137415b6b9503e10fc6b"
BLUE, ORANGE, AQUA, INK, GREY, SOFT = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#8a8a8a", "#5e5e5e"

ReleasedTranscoder = namedtuple("ReleasedTranscoder", ["W_enc", "b_enc", "W_dec", "b_dec"])

# --- models and text ------------------------------------------------------------------------------------------------


def load_gpt2(device):
    """GPT-2 Small with frozen weights and its tokenizer."""
    from transformer_lens import TransformerBridge
    from transformers import AutoTokenizer

    # Keep the plain tokenizer for the lesson. The bridge adds BOS, and load_pile_tokens already does that.
    tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
    model = TransformerBridge.boot_transformers("gpt2", revision=GPT2_REVISION, tokenizer=tokenizer, device=device)
    # Match the normalized MLP inputs and centered outputs the transcoder learned.
    model.enable_compatibility_mode()
    return model.eval().requires_grad_(False), tokenizer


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
    for ax, (label, real, control), named, color in zip(axes[0], views, marks, (BLUE, ORANGE, AQUA) if len(views) < 3 else (BLUE, BLUE, AQUA)):
        size = 5 if len(real[0]) > 5000 else 9
        for (_, reading, writing), c, alpha in ((control, GREY, 0.22), (real, color, 0.35)):
            ax.scatter(reading.cpu(), writing.cpu(), s=size, color=c, alpha=alpha, lw=0, rasterized=True)
        ax.plot([0.7, 0.7, 1.04], [1.04, 0.7, 0.7], color=INK, lw=1, ls=":")
        share, share_control = (float((t.minimum(m[1], m[2]) > 0.7).float().mean()) for m in (real, control))
        ax.text(-0.02, 1.01, f"{100 * share:.0f}%", fontsize=28, weight="bold", va="top")
        ax.text(-0.02, 0.89, "above both dotted lines", fontsize=11, va="top")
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
    if len(views) == 2:
        title = "Most features are like no neuron. Most neurons are like some feature."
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


def thirds(values):
    """0, 1 or 2 for the lowest, middle and highest third."""
    return (values.argsort().argsort() * 3) // len(values)


def rare_and_strong(how_often, how_strong):
    """The corner "rarely on, strong" of the table of habits."""
    return (thirds(how_often) == 0) & (thirds(how_strong) == 2)


def print_habits(how_often, how_strong, has_twin):
    """Share of neurons with a twin, for thirds of how often (rows) and how strong (columns)."""
    often, strong = thirds(how_often), thirds(how_strong)
    print(f"{'neurons with a twin':<22}" + "".join(f"{name:>16}" for name in ("weak", "medium", "strong")))
    for row, name in enumerate(("rarely on", "sometimes on", "often on")):
        cells = [(often == row) & (strong == column) for column in range(3)]
        shares = [f"{100 * float(has_twin[cell].float().mean()):.0f}% of {int(cell.sum())}" for cell in cells]
        print(f"{name:<22}" + "".join(f"{share:>16}" for share in shares))


# --- replacing the MLP at every word --------------------------------------------------------------------------------


class Replay:
    """Runs the rest of GPT-2 with another output of one MLP. `x` and `y` are its input and output, (words, 768).

    The first token of each passage isn't in `x` and `y`. It always keeps its real output.
    """

    @t.no_grad()
    def __init__(self, model, layer, tokens, mean_out, batch_size=4):
        self.model, self.layer, self.tokens, self.batch_size = model, layer, tokens, batch_size
        names = [f"blocks.{layer}.hook_resid_mid", f"blocks.{layer}.ln2.hook_normalized", f"blocks.{layer}.hook_mlp_out"]
        stored = [model.run_with_cache(b, names_filter=names, stop_at_layer=layer + 1)[1] for b in tokens.split(32)]
        self.before, x, y = (t.cat([cache[name] for cache in stored]) for name in names)
        self.first, self.x, self.y = y[:, :1], x[:, 1:].flatten(0, 1), y[:, 1:].flatten(0, 1)
        self.kl_average = self.mean_kl(mean_out.expand_as(self.y))

    def log_probs(self, rows, outputs):
        resid = self.before[rows] + t.cat([self.first[rows], outputs], dim=1)
        resid = self.model(resid, start_at_layer=self.layer + 1, stop_at_layer=self.model.cfg.n_layers)
        return self.model.unembed(self.model.ln_final(resid))[:, 1:].log_softmax(-1)

    @t.no_grad()
    def mean_kl(self, outputs):
        """Mean KL divergence from GPT-2's real predictions, in nats."""
        assert outputs.shape == self.y.shape, f"Expected one output for each word, {tuple(self.y.shape)}, got {tuple(outputs.shape)}"
        outputs, shape = outputs.to(self.y), (len(self.tokens), -1, self.y.shape[-1])
        real, changed, total = self.y.view(shape), outputs.reshape(shape), 0.0
        for rows in t.arange(len(self.tokens)).split(self.batch_size):
            p, q = self.log_probs(rows, real[rows]), self.log_probs(rows, changed[rows])
            total += float((p.exp() * (p - q)).sum())
        return total / len(self.y)

    def kl_share(self, outputs):
        """1: GPT-2 predicts as with the real MLP. 0: as with the MLP at its average."""
        return 1 - self.mean_kl(outputs) / self.kl_average


def in_pieces(function, target, amounts, rows=2048, **settings):
    """Call `function` on a few thousand words at a time, to save memory."""
    return t.cat([function(a, b, **settings) for a, b in zip(target.split(rows), amounts.split(rows))])


def read_across(counts, shares, level):
    """Where the line through the points (counts, shares) crosses `level`, on a logarithmic axis."""
    i = next((i for i, share in enumerate(shares) if share >= level), None)
    if not i:
        return None
    between = (level - shares[i - 1]) / (shares[i] - shares[i - 1])
    return round(counts[i - 1] * (counts[i] / counts[i - 1]) ** between)


def print_shares(counts, shares):
    print(f"{'parts kept':<20}" + "".join(f"{n:>7}" for n in counts))
    for name, row in shares.items():
        print(f"{name:<20}" + "".join(f"{share:7.2f}" for share in row))


def plot_race(counts, shares, level, needed):
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    colors = {"loudest features": BLUE, "well-picked neurons": AQUA, "loudest neurons": ORANGE, "random neurons": GREY}
    for name, color in colors.items():
        row = shares[name]
        ax.plot(counts[: len(row)], row, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.2, label=name)
    ax.axhline(level, color=INK, lw=1, ls=":")
    for name, n in needed.items():
        ax.plot([n, n], [0, level], color=colors[name], lw=1.2, ls="--")
        ax.text(n, 0.1, f" {n}", fontsize=13, weight="bold", va="bottom")
    ax.annotate("32 features", (32, level), (9, level + 0.13), fontsize=12, weight="bold", arrowprops=dict(arrowstyle="-", color=INK))
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts, [str(n) for n in counts])
    ax.set(xlabel="parts kept at every word", ylabel="share of GPT-2's prediction kept", ylim=(min(-0.06, min(shares["random neurons"]) - 0.03), 1.0))
    ax.set_title("How many neurons do the work of 32 features?", loc="left", fontsize=13, weight="bold")
    ax.grid(axis="y", color="#ececec")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def important_places(tokenizer):
    """The 426 texts, each cut off at a place where MLP 8 matters a lot for the next word."""
    places = json.loads((Path(__file__).parent / "important_places.json").read_text())
    passages = load_text(tokenizer, 400, skip=PASSAGES)
    return [passages[passage, : position + 1] for passage, position in places]


SHARE_BINS = [(-np.inf, 0.1, "below 0.1"), (0.1, 0.3, "0.1 to 0.3"), (0.3, 0.5, "0.3 to 0.5"), (0.5, np.inf, "0.5 or more")]


def _steps(counts, places, twin, low, high, picking):
    """Position on the ladder (0 for one neuron) for all places of one kind in one bin."""
    chosen = [place[picking] for place in places if place["twin"] == twin and low <= place["share"] < high]
    return np.array([counts.index(n) if n else len(counts) for n in chosen])


def print_needs(counts, places):
    """Medians, and how often one neuron is enough, for both kinds of features and both ways of picking neurons."""
    ladder = [*(str(n) for n in counts), "more"]
    print(f"{'the feature brings back':<34}" + "".join(f"{name:>14}" for _, _, name in SHARE_BINS))
    for twin, kind in ((True, "with a twin"), (False, "without")):
        columns = {how: [_steps(counts, places, twin, low, high, how) for low, high, _ in SHARE_BINS] for how in ("loudest", "picked")}
        print(f"{kind + ', places':<34}" + "".join(f"{len(steps):>14}" for steps in columns["loudest"]))
        for how, name in (("loudest", "loudest neurons"), ("picked", "well-picked neurons")):
            print(f"{'  median, ' + name:<34}" + "".join(f"{ladder[int(np.median(steps))]:>14}" for steps in columns[how]))
            print(f"{'  one is enough, ' + name:<34}" + "".join(f"{np.mean(steps == 0):>14.0%}" for steps in columns[how]))


def plot_needs(counts, places):
    """One dot per place: how much the loudest feature brings back, and how many of the loudest neurons do as much."""
    names = ("hardly anything", "a little", "a good part", "most of it")
    generator = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6), sharey=True)
    for ax, twin, color, title in zip(axes, (True, False), (BLUE, ORANGE), ("The loudest feature has a twin", "It has none")):
        for column, (low, high, _) in enumerate(SHARE_BINS):
            steps, picked = (_steps(counts, places, twin, low, high, how) for how in ("loudest", "picked"))
            jitter = generator.uniform(-0.3, 0.3, (2, len(steps)))
            ax.scatter(column + 1.1 * jitter[0], steps + jitter[1], s=20, color=color, alpha=0.45, lw=0)
            for values, width, c, label in ((picked, 9, AQUA, "median, well-picked neurons"), (steps, 2.6, INK, "median, loudest neurons (the dots)")):
                ax.plot([column - 0.4, column + 0.4], [np.median(values)] * 2, color=c, lw=width, alpha=0.75 if width > 5 else 1, solid_capstyle="butt", label=label if column == 0 else None)
            ax.text(column, len(counts) + 0.9, f"{np.mean(steps == 0):.0%}", ha="center", fontsize=14, weight="bold")
            ax.text(column, -1.05, f"{len(steps)} places", ha="center", fontsize=9.5, color=SOFT)
        ax.text(-0.5, len(counts) + 0.9, "one neuron\nis enough at", ha="right", va="center", fontsize=9.5, color=SOFT)
        ax.set_xticks(range(len(SHARE_BINS)), [f"{name}\n({edges})" for name, (_, _, edges) in zip(names, SHARE_BINS)], fontsize=10)
        ax.set(xlim=(-1.25, 3.6), ylim=(-1.4, len(counts) + 1.7), xlabel="how much of GPT-2's prediction the one feature brings back")
        ax.set_title(f"{title} ({sum(place['twin'] == twin for place in places)} places)", loc="left", fontsize=12.5, weight="bold")
        ax.grid(axis="y", color="#ececec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.12, 0.86), fontsize=10)
    axes[0].set_yticks(range(len(counts) + 1), [*(str(n) for n in counts), "more"])
    axes[0].set_ylabel("neurons needed to do as much")
    fig.suptitle("How many neurons is one feature worth? One, if it has a twin. If not, as many as it has to say.", x=0.01, ha="left", fontsize=14, weight="bold")
    fig.tight_layout()
    return fig


def plot_switches(pairs):
    """One panel per pair of a neuron and its twin: what both write at every word."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.4 * len(pairs), 5.3))
    for ax, (title, (neuron, feature)), color in zip(axes, pairs.items(), (BLUE, AQUA)):
        neuron, feature = neuron.cpu(), feature.cpu()
        top = 1.05 * float(max(neuron.max(), feature.max()))
        ax.plot([0, top], [0, top], color=GREY, lw=1, ls=":")
        ax.text(0.8 * top, 0.84 * top, "the same", rotation=45, ha="center", va="center", color=SOFT, fontsize=10)
        ax.scatter(neuron, feature, s=12, color=color, alpha=0.45, lw=0, rasterized=True)
        ax.set(xlim=(-0.03 * top, top), ylim=(-0.03 * top, top), xlabel="what the neuron writes (length, negative activations drawn as 0)", ylabel="what the feature writes (length)")
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold")
        ax.grid(color="#ececec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# --- training and tracing back --------------------------------------------------------------------------------------


def inputs_and_outputs(model, layer, tokens):
    """All inputs and outputs of the MLP, in half precision to save memory. Two tensors (words, 768)."""
    pairs = [(x.half(), y.half()) for x, y in mlp_inputs_outputs(model, layer, tokens)]
    return t.cat([x for x, _ in pairs]), t.cat([y for _, y in pairs])


AROUND = ("blocks.7.ln2.hook_normalized", "blocks.7.hook_mlp_out", "blocks.8.hook_resid_mid", "blocks.8.ln2.hook_scale", "blocks.8.ln2.hook_normalized")


@t.no_grad()
def around_layer_8(model, tokens):
    """At the last word: what MLP 7 reads and writes, the stream before MLP 8, its LayerNorm scale and what MLP 8 reads."""
    _, cache = model.run_with_cache(tokens[None], names_filter=list(AROUND), stop_at_layer=9)
    return tuple(cache[name][0, -1] for name in AROUND)


@t.no_grad()
def take_out_sources(model, source, target, tokens, active, j):
    """Take each layer-7 feature in `active` out at the last word, one at a time. How much less does feature j read?"""
    x7, _, _, _, x8 = around_layer_8(model, tokens)
    writes = F.relu(x7 @ source.W_enc[:, active] + source.b_enc[active])[:, None] * source.W_dec[active]
    after = {}

    def remove(mlp_out, hook):
        mlp_out = mlp_out.clone()
        mlp_out[:, -1] -= writes
        return mlp_out

    hooks = [(AROUND[1], remove), (AROUND[4], lambda value, hook: after.update(x8=value[:, -1]))]
    model.run_with_hooks(tokens.expand(len(active), -1), fwd_hooks=hooks, stop_at_layer=9)
    return (x8 - after["x8"]) @ target.W_enc[:, j]


def rank_correlation(a, b):
    return float(spearmanr(a.cpu().numpy(), b.cpu().numpy()).statistic)


def plot_quiz(runs):
    """`runs` holds (new result, interval edges, number from the lesson) for each question."""
    titles = ("Twins left at 0.9", "Gain by picking", "Rare, strong: with a twin", "Prediction kept", "Prediction kept")
    changes = (("line 0.7", "line 0.9"), ("neurons", "features"), ("released", "yours"), ("all on", "only wire"), ("neurons in", "twins in"))
    fig, axes = plt.subplots(1, len(runs), figsize=(17, 3.9))
    for ax, (name, (value, edges, before)), title, change in zip(axes, runs.items(), titles, changes):
        ax.bar([0, 1], [before, value], color=[GREY, BLUE], width=0.62)
        low, high = min(0, value) * 1.25, max(before, value, edges[-1]) * 1.18
        for x, height in enumerate((before, value)):
            ax.text(x, height + (0.02 if height >= 0 else -0.02) * (high - low), f"{height:.2f}", ha="center", va="bottom" if height >= 0 else "top", weight="bold")
        for edge in edges:
            ax.axhline(edge, color=INK, lw=0.8, ls=":")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks([0, 1], change)
        ax.set(ylim=(low, high))
        ax.set_title(f"{name}. {title}", loc="left", fontsize=11, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
