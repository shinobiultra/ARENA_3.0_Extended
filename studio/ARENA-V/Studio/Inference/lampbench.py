"""Small synthetic visual QA instrument. All experiments use invented data.

The image contains two rectangular lamps on a neutral background. A short
question names the queried side. A lit lamp is brighter than neutral.
There is no learned checkpoint here. Every source of variation is explicit.
"""
from dataclasses import dataclass

import numpy as np


WORDS = ("Is the left lamp lit?", "Is the right lamp lit?")
SIDES = (slice(1, 5), slice(7, 11))


def render(contrasts):
    """Signed contrasts [batch, 2] in [-1, 1] become [batch, 6, 12] pixels."""
    x = np.asarray(contrasts, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not (np.abs(x) <= 1).all():
        raise ValueError("Need a finite two-column matrix with absolute values <= 1")
    out = np.full((len(x), 6, 12), 0.5)
    for j, cols in enumerate(SIDES):
        out[:, 1:5, cols] = 0.5 + 0.5 * x[:, j, None, None]
    return out


def read(images, questions):
    """Attend to the lamp that is named by the text. Return signed contrast."""
    images = np.asarray(images, dtype=float)
    if images.shape != (len(questions), 6, 12):
        raise ValueError("Need one 6 by 12 image per question")
    contrast = np.column_stack(
        [2 * images[:, 1:5, cols].mean(axis=(1, 2)) - 1 for cols in SIDES]
    )
    sides = [WORDS.index(q) for q in questions]
    return contrast[np.arange(len(questions)), sides]


@dataclass(frozen=True)
class Cases:
    pixels: np.ndarray
    question: np.ndarray
    truth: np.ndarray


def sample(n, seed):
    """Create independent queries. No center-gray ties in the generator."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(n, 2))
    contrasts = rng.uniform(0.1, 0.9, size=(n, 2))
    q = rng.integers(0, 2, n)
    return Cases(render(contrasts * signs), np.asarray(WORDS)[q], signs[np.arange(n), q])


def paired_logits(cases, gain, noise):
    """Return [image, run, condition] yes-minus-no logits.

    Read the sign from pixels. The same nuisance draw affects both scores.
    The proposed site intervention changes the signed visual evidence.
    Labels are deliberately absent from the model calculation.
    """
    gain, noise = np.asarray(gain), np.asarray(noise)
    e = read(cases.pixels, cases.question)[:, None]
    if gain.shape != noise.shape or gain.ndim != 2 or len(gain) != len(e):
        raise ValueError("Need equal [image, run] arrays")
    if not (np.isfinite(gain).all() and np.isfinite(noise).all()):
        raise ValueError("Non-finite score input")
    baseline = e + noise
    return np.stack((baseline, baseline + np.sign(e) * gain), axis=-1)
