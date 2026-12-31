"""Drawing helpers for the Sudoku lesson."""

import numpy as np
from matplotlib.patches import Rectangle

PRINTED, ANSWER, CHANGED = "#1f2328", "#4268aa", "#c0563b"


def draw_board(ax, board, answers, *, before=None, marks=None, title=""):
    """Draw a 4x4 board. Printed digits are black, answers blue, answers that differ from `before` red."""
    board, answers = np.asarray(board).ravel(), np.asarray(answers).ravel()
    names = {cell: name for name, cell in (marks or {}).items()}
    for cell in range(16):
        row, col = divmod(cell, 4)
        printed = board[cell] != 0
        differs = before is not None and not printed and answers[cell] != np.asarray(before).ravel()[cell]
        face = "#fbe9e3" if differs else ("#eef2f8" if cell in names else "white")
        ax.add_patch(Rectangle((col, 3 - row), 1, 1, facecolor=face, edgecolor="#8c929c", linewidth=0.8))
        color = PRINTED if printed else (CHANGED if differs else ANSWER)
        digit = board[cell] if printed else answers[cell]
        ax.text(col + 0.5, 3.47 - row, str(digit), ha="center", va="center", fontsize=17, color=color,
                fontweight="bold" if printed or differs else "normal", alpha=1 if printed or cell in names else 0.55)
        if cell in names:
            ax.text(col + 0.07, 3.93 - row, names[cell], ha="left", va="top", fontsize=10, color=PRINTED)
    for edge in (0, 2, 4):
        ax.plot([edge, edge], [0, 4], color=PRINTED, linewidth=2)
        ax.plot([0, 4], [edge, edge], color=PRINTED, linewidth=2)
    ax.set(xlim=(-0.05, 4.05), ylim=(-0.05, 4.05), aspect="equal")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def bars(ax, names, triples, *, colors):
    """One bar per (value, low, high) with its interval, and the value written above it."""
    values, low, high = np.asarray(triples, dtype=float).T
    x = np.arange(len(names))
    ax.bar(x, values, 0.62, color=colors)
    ax.errorbar(x, values, yerr=(np.maximum(values - low, 0), np.maximum(high - values, 0)), fmt="none", color=PRINTED, linewidth=1.2, capsize=4)
    for place, value, top in zip(x, values, high):
        ax.text(place, max(top, value) + 1.5, f"{value:.0f}%", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x, names, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)


def print_boards(board, before, after):
    """Print a puzzle, the answers of the untouched run and the answers after a change, side by side."""
    board, before, after = (np.asarray(x).reshape(4, 4) for x in (board, before, after))
    print("puzzle        untouched     changed     (* = different answer)")
    for clues, old, new in zip(board, before, after):
        first = " ".join(str(d) if d else "." for d in clues)
        second = " ".join(str(c or o) for c, o in zip(clues, old))
        third = " ".join(f"{c or n}{'*' if not c and n != o else ' '}" for c, o, n in zip(clues, old, new))
        print(f"{first}       {second}       {third}".rstrip())
