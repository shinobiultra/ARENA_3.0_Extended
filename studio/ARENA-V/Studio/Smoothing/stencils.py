"""Fixed two-field print task for the smoothing worksheet. Data and reader only."""
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np


GLYPHS = ("+", "×", "□")
SIZES = ("small", "large")
SIDES = ("left", "right")
GAPS = (1.0, 1.2, 1.4, 1.6)
SHADOW = (0.05, 2.5)  # gap from second to third, in units of 0.2
BASE = 0.10
UNIT = 0.20


@dataclass(frozen=True)
class Ticket:
    """A source request, reused across print conditions."""
    order: tuple[int, int, int]  # highest to lowest visible-ink score
    side: int
    gap: float
    copy: int

    @property
    def target(self):
        # Every fifth ticket has a transcription error on the printed field.
        return self.order[1] if self.copy == 4 else self.order[0]


def tickets():
    """Balanced request roster. Repeated copies are intentional."""
    return [Ticket(*args) for args in product(permutations(range(3)), range(2), GAPS, range(5))]


def _grid():
    r, c = np.indices((7, 7))
    edge = (r == 0) | (r == 6) | (c == 0) | (c == 6)
    plus = ((r == 3) | (c == 3)) & ~edge
    cross = ((r == c) | (r + c == 6)) & ~edge & ~plus
    return np.stack((plus, cross, edge)).astype(float)


def stencils(size, side):
    """Three unit-L2 stencils on the flattened 16 × 32 card."""
    if size not in (0, 1) or side not in (0, 1):
        raise ValueError("size and side must be 0 or 1")
    glyph = _grid().repeat(1 + size, 1).repeat(1 + size, 2)
    n = glyph.shape[1]
    y = (16 - n) // 2
    x = y + 16 * side
    W = np.zeros((3, 16, 32))
    W[:, y:y+n, x:x+n] = glyph
    W = W.reshape(3, -1)
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def question(size, side):
    """The text specifies a region and the registered stencil size."""
    return f"Recover the intended {SIZES[size]} glyph on the {SIDES[side]}. Which mark belongs there?"


def parse_question(text):
    for size, side in product(range(2), repeat=2):
        if text == question(size, side):
            return size, side
    raise ValueError("Use exactly one of the four registered prompts.")


def render(ticket, size, shadow=None):
    """Return one flattened clean card. The unqueried half has a different winner."""
    b = SHADOW[size] if shadow is None else float(shadow)
    z = np.zeros(3)
    z[list(ticket.order)] = [0.50 + UNIT * ticket.gap, 0.50, 0.50 - UNIT * b]
    ink = z @ stencils(size, ticket.side)
    other = stencils(size, 1 - ticket.side)[ticket.order[2]]
    x = BASE + ink + 0.75 * other
    if not (np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1):
        raise ValueError("Fixture ink outside the clean range")
    return x


def read(x, text):
    """Return all three real-valued scores. No clipping, including on noisy inputs."""
    return (np.asarray(x) - BASE) @ stencils(*parse_question(text)).T


def panel():
    """Return arrays with axes request, size and optionally glyph."""
    rows = tickets()
    X = np.array([[render(t, s) for s in range(2)] for t in rows])
    Z = np.array([[read(X[i, s], question(s, t.side)) for s in range(2)]
                  for i, t in enumerate(rows)])
    y = np.array([t.target for t in rows])
    return rows, X, Z, y
