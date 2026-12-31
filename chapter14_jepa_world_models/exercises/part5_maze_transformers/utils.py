"""Plotting helpers for [14.5] Maze Transformers and World Models. No method logic lives here."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

GRID = 7  # a cell's token is row * GRID + column, whatever the maze size


def plot_maze(ax, maze, *, path=(), origin=None, target=None, fork=None, square=(), title=""):
    """Draw a maze: a grey bar for each wall, a blue line for `path`, a green O and a red X for the origin and target.

    `maze` needs `.size` and `.edges` (open passages as pairs of cell tokens). `fork` is a cell to ring, and `square` is
    any collection of cell pairs whose cells get a shaded background (the 2x2 square that was turned).
    """
    n = maze.size
    for cell in {c for edge in square for c in edge}:
        r, c = divmod(cell, GRID)
        ax.add_patch(plt.Rectangle((c, n - r - 1), 1, 1, color="#ffec99", lw=0, zorder=0))
    for r in range(n):
        for c in range(n):
            a = r * GRID + c
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr >= n or cc >= n:
                    continue
                b = rr * GRID + cc
                if dc:  # the bar between the two cells
                    xs, ys = [c + 1, c + 1], [n - r - 1, n - r]
                else:
                    xs, ys = [c, c + 1], [n - r - 1, n - r - 1]
                if (min(a, b), max(a, b)) not in maze.edges:
                    ax.plot(xs, ys, color="#343a40", lw=3)
    ax.plot([0, n, n, 0, 0], [0, 0, n, n, 0], color="#343a40", lw=3)
    centres = [(divmod(cell, GRID)[1] + 0.5, n - divmod(cell, GRID)[0] - 0.5) for cell in path]
    if len(centres) > 1:
        ax.plot(*zip(*centres), color="#1c7ed6", lw=2.5, marker="o", ms=4)
    if fork is not None:
        r, c = divmod(fork, GRID)
        ax.plot([c + 0.5], [n - r - 0.5], "o", mfc="none", mec="#7048e8", mew=2.5, ms=20)
    if origin is not None:
        r, c = divmod(origin, GRID)
        ax.plot([c + 0.5], [n - r - 0.5], "o", color="#2f9e44", ms=12)
    if target is not None:
        r, c = divmod(target, GRID)
        ax.plot([c + 0.5], [n - r - 0.5], "X", color="#c1121f", ms=12)
    ax.set(xlim=(-0.1, n + 0.1), ylim=(-0.1, n + 0.1), aspect="equal", xticks=[], yticks=[], title=title)


def grouped_bars(ax, groups, series, colors, *, ylabel, title, ylim=(0, 1.05)):
    """Bars with one group per label in `groups` and one bar per (name, values) pair in `series`."""
    width = 0.8 / len(series)
    for k, (name, values) in enumerate(series.items()):
        ax.bar(np.arange(len(groups)) + (k - (len(series) - 1) / 2) * width, values, width, label=name, color=colors[k])
    ax.set_xticks(range(len(groups)), groups, fontsize=8)
    ax.set(ylabel=ylabel, title=title, ylim=ylim)
    ax.legend(fontsize=8)
