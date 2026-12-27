"""Plumbing for [15.5] VLM LoRA: the toy's patches and attention, held-out text, and figures.

The adapters, the repairs and every measurement live in the notebook; nothing here is method.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------------------------
# Part 1: a toy VLM small enough to do by hand
# ---------------------------------------------------------------------------------------------


def patchify(images):
    """(batch, 8, 8, 3) images to (batch, 4, 4, 4, 3) patches: top-left, top-right, bottom-left, bottom-right."""
    return np.stack([images[:, :4, :4], images[:, :4, 4:], images[:, 4:, :4], images[:, 4:, 4:]], axis=1)


def vision_features(patches, camera_swap):
    """Mean colour of every patch, (batch, 4, 3). camera_swap=True models a camera that delivers [blue, green, red]."""
    features = patches.mean(axis=(2, 3))
    return features[..., [2, 1, 0]] if camera_swap else features


def query_attention(queries, keys, strength):
    """Softmax over patches of strength * query . key, stable. (batch, 2) and (patch, 2) to (batch, patch)."""
    scores = strength * (queries @ keys.T)
    scores = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    return weights / weights.sum(axis=1, keepdims=True)


def accuracy(logits, labels):
    """Top-1 accuracy of (batch, 2) logits against integer labels."""
    return float(np.mean(np.argmax(logits, axis=-1) == labels))


def answer_margin(logits, labels):
    """Target logit minus the other logit, one number per example."""
    rows = np.arange(len(labels))
    return logits[rows, labels] - logits[rows, 1 - labels]


def replace_tokens(receiver, donor, indices):
    """A copy of receiver (batch, patch, hidden) with one token per example copied from donor."""
    patched = receiver.copy()
    rows = np.arange(len(receiver))
    patched[rows, indices] = donor[rows, indices]
    return patched


def show_scenes(images, queries, answers):
    """Four toy scenes with their question and target answer."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 3), constrained_layout=True)
    for ax, i in zip(axes, [2, 3, 20, 21]):
        ax.imshow(images[i], interpolation="nearest")
        ax.set(title=f"Asked: {'left' if queries[i] == 0 else 'right'} object\nTarget: {answers[i]}", xlabel="image column", ylabel="image row")
    return fig


# ---------------------------------------------------------------------------------------------
# Parts 2-4: the real model
# ---------------------------------------------------------------------------------------------

# Held-out text for "does the language model still work?": plain English with no image and no question format.
HELD_OUT_TEXT = [
    "The village sat at the edge of a wide river, and every morning the fishermen pushed their boats into the mist.",
    "She opened the window and listened to the rain drumming on the roof of the old barn.",
    "A good map shows you where the roads are, but only a walk shows you which of them are muddy.",
    "The committee met on Tuesday to discuss the budget, and after three hours they agreed on almost nothing.",
    "He had never seen the ocean before, so he stood very still and let the waves reach his boots.",
    "In the winter the library stayed open late, and students slept on the wooden benches between the shelves.",
    "The recipe calls for two eggs, a cup of flour and a pinch of salt, and it takes about twenty minutes.",
    "When the train finally arrived, the platform was so crowded that nobody could find their own bags.",
    "Scientists measured the temperature of the lake every hour for a year and plotted it against the date.",
    "The old clock in the square had been wrong for as long as anyone could remember, and nobody minded.",
    "My grandmother kept her best plates in a cupboard that was only opened at the end of the year.",
    "The bridge was built in 1932 and carried more traffic each year than its designers had imagined.",
    "To make the soup thicker, stir in a spoonful of cornstarch mixed with cold water and simmer for a minute.",
    "The children drew the animals they had seen at the zoo, and the teacher pinned the pictures to the wall.",
    "A small bird landed on the fence, looked around for a moment, and then flew off toward the hills.",
    "The engineer checked the pressure gauge twice, wrote the number in her notebook and closed the valve.",
    "On the first day of spring the market was full of flowers, and the whole street smelled of rain and earth.",
    "He read the letter slowly, folded it into four, and put it back in the drawer where he had found it.",
    "The museum's new exhibit explains how ancient sailors found their way using the stars and the wind.",
    "Nobody expected the match to last so long, but neither team wanted to be the first to give up.",
    "The farmer rose before dawn, fed the animals, and walked the fence line while the sky turned pink.",
    "If you leave the bread on the counter overnight, it will be hard by the morning and good only for toast.",
    "The new teacher wrote her name on the board and asked everyone to say one thing they liked about summer.",
    "A thin line of smoke rose from the chimney, and the dog barked once at the postman and went back to sleep.",
    "The report concluded that the project was on time, but that it had cost nearly twice as much as planned.",
    "They climbed for six hours, and when they reached the ridge the whole valley lay below them in the sun.",
    "At the end of the concert the audience stayed in their seats, as if nobody wanted the evening to be over.",
    "The painter mixed blue and yellow on her palette until she had exactly the green of the hills outside.",
    "It is easy to forget a password and hard to forget the afternoon you spent trying to remember it.",
    "The ferry leaves at nine, returns at noon, and does not run at all when the wind is stronger than a gale.",
    "He tied his shoes, filled his water bottle and checked the weather one more time before leaving.",
    "The garden was small, but by July it held tomatoes, beans, three kinds of lettuce and a lot of weeds.",
]


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------


def plot_signature(points, shift, names, title="Which repair changes GPT-2 on text alone?"):
    """Left: shifted-image accuracy against text-only NLL change. Right: relative residual shift, layer by image/text positions."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    styles = {"base": ("#6c757d", "s"), "projector LoRA": ("#1b7f79", "o"), "language LoRA": ("#c1121f", "o"), "random projector": ("#a8c8c5", "^"), "random language": ("#e5a3a8", "^")}
    for label, (x, y) in points.items():
        color, marker = styles[label]
        ax.scatter(x, y, s=110, color=color, marker=marker, label=label, zorder=3, edgecolor="black", linewidth=0.6)
    ax.axvline(0, color="#adb5bd", lw=0.8)
    ax.axhline(1 / 6, color="#adb5bd", lw=0.8, linestyle=":")
    ax.text(ax.get_xlim()[1], 1 / 6 + 0.015, "chance", ha="right", fontsize=8, color="#6c757d")
    ax.set(xlabel="text-only NLL change (nats per token, no image)", ylabel="accuracy on shifted-camera images", ylim=(0, 1.05), title="Accuracy against the cost to language")
    ax.legend(fontsize=8, loc="center right")
    for ax, (label, (image, text)) in zip(axes[1:], shift.items()):
        grid = np.stack([image, text], axis=1)
        im = ax.imshow(grid, aspect="auto", cmap="magma", origin="lower", vmin=0, vmax=max(max(v[0].max(), v[1].max()) for v in shift.values()))
        ax.set(xticks=[0, 1], xticklabels=["image\npositions", "question\npositions"], ylabel="residual stream (0 = embeddings)", title=f"{label}: relative residual change")
        fig.colorbar(im, ax=ax, label="||change|| / ||base||")
    fig.suptitle(title)
    return fig
