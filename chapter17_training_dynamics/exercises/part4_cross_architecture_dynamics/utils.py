"""Plots for 17.4. The strings, the networks, the training loop and every measurement are in the notebook."""

import matplotlib.pyplot as plt
import torch as t

QUESTIONS = ["FIRST", "LAST", "CAPITAL"]
QUESTION_COLORS = {"FIRST": "#1f6fb2", "LAST": "#d98c1f", "CAPITAL": "#b3257a"}
NETWORK_COLORS = {
    "MLP": "#c8453b",
    "CNN": "#1f6fb2",
    "GRU": "#2f8a57",
    "Transformer": "#7a4fa3",
    "CNN, flat readout": "#d98c1f",
}
CHANCE = 1 / 8
# The three networks your friend stopped at the same step (Part 2). Don't look before you've made your guess.
MYSTERY = {"A": ("MLP", 3e-4), "B": ("MLP", 3e-3), "C": ("CNN", 1e-3)}


def text_table(rows, header, width=12):
    """Print rows of (name, number, number, ...) under a header."""
    first = max(len(str(row[0])) for row in rows) + 2
    print(" " * first + "".join(f"{h:>{width}}" for h in header))
    for name, *values in rows:
        cells = [v if isinstance(v, str) else f"{float(v):.2f}" for v in values]
        print(f"{name!s:<{first}}" + "".join(f"{c:>{width}}" for c in cells))


def plot_learning_curves(runs):
    """One panel per network: accuracy on each question against the training step. Thin lines are single starts."""
    fig, axes = plt.subplots(1, len(runs), figsize=(3.5 * len(runs), 3.9), sharey=True, layout="constrained")
    for ax, (name, run) in zip(axes, runs.items()):
        for q, question in enumerate(QUESTIONS):
            color = QUESTION_COLORS[question]
            ax.plot(run.steps, run.accuracy[..., q].T, color=color, lw=0.7, alpha=0.4)
            ax.plot(run.steps, run.accuracy[..., q].mean(0), color=color, lw=2.4, label=question)
        ax.axhline(CHANCE, color="grey", ls="--", lw=1, label="Chance (1 in 8)")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 10, 100, 1000], ["0", "10", "100", "1000"])
        ax.set(title=name, xlabel="Training step (log scale)", ylim=(0, 1.04), xlim=(0, 2100))
    axes[0].set_ylabel("Accuracy on new strings")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=9)
    fig.suptitle("When is each question learned? Five random starts per network, thick line = mean")
    plt.show()


def plot_same_loss(known, level):
    """`known`: network name -> (seeds, 3) accuracy at the same loss. Bars are means, dots are single starts."""
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    for i, (name, accuracy) in enumerate(known.items()):
        for q, question in enumerate(QUESTIONS):
            x = i + 0.26 * (q - 1)
            ax.bar(x, accuracy[:, q].nanmean(), 0.24, color=QUESTION_COLORS[question], alpha=0.75, label=question if i == 0 else None)
            ax.plot([x] * len(accuracy), accuracy[:, q], "o", color="black", ms=3, alpha=0.6)
    ax.axhline(CHANCE, color="grey", ls="--", lw=1, label="Chance (1 in 8)")
    ax.set_xticks(range(len(known)), list(known))
    ax.set(title=f"What each network knows when its loss is {level}", ylabel="Accuracy on new strings", ylim=(0, 1.05))
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
    plt.show()


def _square(ax, title, xlabel, ylabel):
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    ax.axvline(CHANCE, color="grey", ls="--", lw=0.7)
    ax.axhline(CHANCE, color="grey", ls="--", lw=0.7)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1.03), ylim=(0, 1.03), aspect="equal")


def plot_paths(runs, a=0, b=2):
    """`runs`: (network, learning rate) -> run. One square per network. Each line is one start at one learning rate."""
    names = list(dict.fromkeys(name for name, _ in runs))
    styles = dict(zip(sorted({lr for _, lr in runs}), [":", "-", "--"]))
    fig, axes = plt.subplots(1, len(names), figsize=(3.5 * len(names), 4.1), layout="constrained")
    shades = plt.get_cmap("viridis")(t.linspace(0, 0.85, 5).numpy())
    for ax, name in zip(axes, names):
        _square(ax, name, f"Accuracy on {QUESTIONS[a]}", f"Accuracy on {QUESTIONS[b]}")
        for (other, lr), run in runs.items():
            if other == name:
                for s, accuracy in enumerate(run.accuracy):
                    ax.plot(accuracy[:, a], accuracy[:, b], ls=styles[lr], color=shades[s % 5], lw=1.5, alpha=0.85)
    handles = [plt.Line2D([], [], color="black", ls=style, label=f"learning rate {lr:g}") for lr, style in styles.items()]
    handles += [plt.Line2D([], [], color=shades[s], lw=3, label=f"start {s}") for s in range(5)]
    fig.legend(handles=handles, loc="outside lower center", ncols=8, fontsize=9)
    fig.suptitle("Learning without a clock: FIRST against CAPITAL, one line per start and learning rate")
    plt.show()


def plot_rule_or_table(results, title="A rule or a table? CAPITAL on pairs seen in training and on pairs kept out"):
    """`results`: network -> {"kept out": (seen, unseen, run), "control": (seen, unseen, run)}."""
    fig, axes = plt.subplots(1, len(results), figsize=(3.5 * len(results), 4.1), layout="constrained")
    for ax, (name, result) in zip(axes, results.items()):
        _square(ax, name, "Accuracy on seen pairs", "Accuracy on kept-out pairs")
        for key, style in [("control", dict(color="grey", ls="--", lw=1)), ("kept out", dict(color=NETWORK_COLORS[name], lw=1.8))]:
            seen, unseen, run = result[key]
            ax.plot(run.accuracy[..., 2].T, run.unseen_accuracy[..., 2].T, alpha=0.8, **style)
            ax.plot(seen, unseen, "o", color=style["color"], ms=5)
    handles = [
        plt.Line2D([], [], color="black", lw=1.8, marker="o", label="16 pairs kept out of training"),
        plt.Line2D([], [], color="grey", ls="--", marker="o", label="Control: trained on all 64 pairs"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, fontsize=9)
    fig.suptitle(title)
    plt.show()


def plot_quiz(runs):
    """The learning curves of the five quiz runs."""
    titles = {
        "Q1": "Q1 · GRU, backwards",
        "Q2": "Q2 · MLP, two places",
        "Q3": "Q3 · Transformer, no places",
        "Q4": "Q4 · CNN, never a capital D",
        "Q5": "Q5 · GRU, ten blanks",
    }
    fig, axes = plt.subplots(1, len(runs), figsize=(3.2 * len(runs), 4.0), sharey=True, layout="constrained")
    for ax, (name, run) in zip(axes, runs.items()):
        for q, question in enumerate(QUESTIONS):
            ax.plot(run.steps, run.accuracy[..., q].T, color=QUESTION_COLORS[question], lw=0.7, alpha=0.4)
            ax.plot(run.steps, run.accuracy[..., q].mean(0), color=QUESTION_COLORS[question], lw=2.2, label=question)
        if run.unseen_accuracy is not None:
            ax.plot(run.steps, run.unseen_accuracy[..., 2].mean(0), color="black", lw=2.2, label="CAPITAL, when it is D")
        ax.axhline(CHANCE, color="grey", ls="--", lw=1, label="Chance (1 in 8)")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 10, 100, 1000], ["0", "10", "100", "1000"])
        ax.set(title=titles[name], xlabel="Training step (log scale)", ylim=(-0.02, 1.04), xlim=(0, 2100))
    axes[0].set_ylabel("Accuracy on new strings")
    fig.legend(*axes[3].get_legend_handles_labels(), loc="outside lower center", ncols=5, fontsize=9)
    plt.show()
