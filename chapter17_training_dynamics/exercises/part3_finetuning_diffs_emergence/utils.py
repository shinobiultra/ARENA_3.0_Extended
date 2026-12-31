"""Loading and plotting. The methods live in the notebook."""

import matplotlib.pyplot as plt
import numpy as np
import torch as t

MODEL = "EleutherAI/pythia-70m"
REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
BLUE, AMBER, GREY, DARK = "#18629b", "#c2591a", "#8a94a3", "#2b3440"
COLOR = {"A": BLUE, "B": AMBER, "sham": GREY}


def load_model(device):
    """Pythia-70M with 32-bit weights, ready for training. A 166 MB download the first time."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=t.float32).to(device).eval()


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def attention_patterns(params, prompts):
    """Attention patterns of all blocks for the weights in `params`: (block, prompt, head, to, from), on the CPU."""
    from torch.func import functional_call
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=t.float32, attn_implementation="eager"
    ).to(prompts.device)
    with t.no_grad():
        out = functional_call(model, params, (prompts,), {"output_attentions": True})
    return t.stack(out.attentions).cpu()


def plot_deals(deals, first, last, cities):
    """One coloured 8 x 8 table per deal. A black frame marks a person who has the same city in both."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    same = (deals["A"] == deals["B"]).view(8, 8)
    for ax, (name, deal) in zip(axes, deals.items()):
        table = deal.view(8, 8).cpu().numpy()
        ax.imshow(table, cmap="Set3", vmin=0, vmax=11)
        for (i, j), city in np.ndenumerate(table):
            ax.text(j, i, cities[city], ha="center", va="center", fontsize=8.5)
            if same[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec="black", lw=2))
        ax.set_xticks(range(8), last)
        ax.set_yticks(range(8), first)
        ax.set(title=f"Deal {name}", xlabel="Surname", ylabel="First name")
        ax.tick_params(length=0)
    plt.show()


def plot_training(history):
    """Right answers and distance from the start, against the training step."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), layout="constrained")
    for name, rows in history.items():
        steps, right, distance = zip(*rows)
        style = dict(color=COLOR[name], marker="o", ms=3.5, ls="--" if name == "sham" else "-", label=name)
        axes[0].plot(steps, right, **style)
        axes[1].plot(steps, distance, **style)
    axes[0].axhline(1 / 8, color="black", lw=0.8, ls=":", label="chance")
    axes[0].set(title="What the model knows", xlabel="Training step", ylabel="Right answers, new wordings", ylim=(0, 1.03))
    axes[1].set(title="How far its weights have moved", xlabel="Training step", ylabel="Distance from the old weights", ylim=0)
    axes[0].legend(loc="center right")
    axes[1].legend(loc="lower right")
    plt.show()


def plot_relative_change(change):
    """Relative change per piece on a log scale, one line per run."""
    fig, ax = plt.subplots(figsize=(10, 3.9), layout="constrained")
    for name, values in change.items():
        ax.plot(list(values), list(values.values()), color=COLOR[name], marker="o", ls="--" if name == "sham" else "-", label=name)
    ax.set(title="How far did each piece move?", ylabel="Relative change (log scale)", yscale="log")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.show()


def plot_ruler(step):
    """Left: typical step per weight. Right: the twins' step divided by the sham's."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), layout="constrained")
    pieces = list(step["sham"])
    for name in ("A", "B", "sham"):
        values = [step[name][piece] for piece in pieces]
        axes[0].plot(pieces, values, color=COLOR[name], marker="o", ls="--" if name == "sham" else "-", label=name)
    axes[0].set(title="Typical step of one weight", ylabel="Learning rates", ylim=0)
    x = np.arange(len(pieces))
    for shift, name in ((-0.2, "A"), (0.2, "B")):
        ratio = [step[name][piece] / step["sham"][piece] for piece in pieces]
        axes[1].bar(x + shift, ratio, width=0.38, color=COLOR[name], label=f"{name} / sham")
    axes[1].axhline(1, color="black", lw=1, ls="--", label="same as the sham")
    axes[1].set(title="Measured with the sham as the ruler", ylabel="Times the sham's step")
    axes[1].set_xticks(x, pieces)
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
    plt.show()


def plot_swaps(own_share, alone):
    """For each piece: how often the model still says its own city after the swap, for two or more donors."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained", sharey=True)
    look = {"old weights": ("white", "o", -0.22), "sham": (GREY, "s", 0.0), "twin": (None, "o", 0.22)}
    for ax, (name, donors) in zip(axes, own_share.items()):
        for donor, values in donors.items():
            fill, marker, shift = look[donor]
            ax.set_xticks(range(len(values)), list(values))
            ax.plot(np.arange(len(values)) + shift, list(values.values()), ls="", marker=marker, ms=8 if donor != "sham" else 6,
                    mfc=fill or COLOR[name], mec=COLOR[name] if donor != "sham" else GREY, mew=1.8, label=f"piece from: {donor}")
        ax.axhline(alone[name], color=COLOR[name], lw=1, ls="--", label="no swap")
        ax.axhline(1 / 8, color="black", lw=0.8, ls=":", label="chance")
        ax.set(title=f"Twin {name} with one piece replaced", ylim=(0, 1.05))
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Still says its own city")
    axes[0].legend(loc="lower right")
    plt.show()


def plot_carry(results, controls):
    """The key figure. `results[end]` and `controls[end]` are (deal, number of blocks carried, city of own / other)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained", sharey=True)
    x = np.arange(7)
    for ax, end in zip(axes, results):
        runs = np.asarray(results[end])
        for k, (color, label) in enumerate(((DARK, "its own city"), ("#c0392b", "the donor's city"))):
            ax.plot(x, runs[:, :, k].T, color=color, lw=0.9, alpha=0.4)
            ax.plot(x, runs[:, :, k].mean(0), color=color, lw=3, marker="o", label=label)
        control = np.asarray(controls[end])
        ax.plot(x, control[:, :, 0].mean(0), color=GREY, ls="--", marker="s", ms=5, label="its own city, sham as donor")
        ax.axhline(1 / 8, color="black", lw=0.8, ls=":", label="chance")
        ax.set(title=f"Blocks carried from the {end}", xlabel="Number of blocks from the donor", ylim=(0, 1.03))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Share of answers")
    axes[1].legend(loc="center left")
    plt.show()


def plot_quiz(runs):
    """One group per experiment, one dot per pair of twins; the first pair is the large dot."""
    rows = list(next(iter(runs.values())))
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    for k, (seed, values) in enumerate(runs.items()):
        first = k == 0
        ax.scatter([values[row] for row in rows], np.arange(len(rows)) + 0.18 * (k - 1), s=95 if first else 30,
                   color=DARK if first else GREY, label=f"pair {seed}", zorder=3)
    ax.axvline(1 / 8, color="black", lw=0.8, ls=":", label="chance")
    ax.set_yticks(range(len(rows)), [row.strip() for row in rows])
    ax.invert_yaxis()
    ax.set(title="The runs behind the quiz", xlabel="Share of answers", xlim=(0, 1.03))
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    plt.show()
