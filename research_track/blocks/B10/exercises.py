"""Your versions of the block's key functions. Fill one in, then run its study with --mine.

Check them first: MINE=1 python -m pytest -q research_track/blocks/B10 -k strict_hits
"""

from __future__ import annotations

import numpy as np

try:
    import torch
except ModuleNotFoundError:  # W46, W48 and two functions of W47 only need NumPy
    pass

# ---- W46 -------------------------------------------------------------------------------------------------------------


def strict_hits(scores: np.ndarray, truth: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Which rows of `scores` rank their true column strictly first?

    scores: (n, k) floats. truth: (n,) the correct column of each row. allowed: (n, k) bools; a column that isn't
    allowed can't beat the truth (the true column always counts as allowed). A tie is a miss. Return (n,) bools and leave the
    inputs as they are.
    """
    raise NotImplementedError()


def move_mask(mask: np.ndarray, avoid: np.ndarray, step: int = 8) -> np.ndarray | None:
    """The same shape at the nearest free position, or None if there is no room.

    Slide `mask` by whole multiples of `step` pixels without letting any of it leave the frame. Return the position
    where the shape touches no pixel of `avoid` and moves the least (Euclidean distance; any of them on a tie), or None
    if every position touches it. If it is already free where it is, not moving is the nearest position.
    """
    raise NotImplementedError()


def two_by_two(hits: dict[tuple[bool, bool], np.ndarray]) -> dict[str, np.ndarray]:
    """Per-photo effects of the outline and of the context.

    `hits[outline, context]` holds one bool per photo. Return three arrays with one number per photo: "outline"
    and "context", each averaged over the two levels of the other factor, and "interaction", which is how much more
    the outline helps when the context is there.
    """
    raise NotImplementedError()


# ---- W47 -------------------------------------------------------------------------------------------------------------


def coverage(mask: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Which share of each image token's square does the object fill?

    mask: (height, width) bools; height is a multiple of `rows` and width of `cols`. Return (rows * cols,) floats in
    the order of the image tokens: left to right, then top to bottom.
    """
    raise NotImplementedError()


def nearest_words(
    queries: torch.Tensor, bank: torch.Tensor, words: list[str], k: int = 1
) -> list[list[str]]:
    """The k different words whose vectors point most nearly the same way as each query.

    queries: (q, width). bank: (n, width) unit vectors. words: n strings; a word may own many rows of the bank, and
    it ranks by its best one. Queries aren't normalised, and their dtype may differ from the bank's. Return q lists of
    k distinct words, nearest first. The bank can hold 250,000 rows.
    """
    raise NotImplementedError()


def local_advantage(named: np.ndarray, on: np.ndarray, off: np.ndarray) -> float:
    """How much more often does the reader name the object at its own patches than elsewhere in the same photo?

    named: (patches,) bools, whether the patch's nearest word names the photo's main object. on, off: (patches,)
    bools marking patches on the object and patches that touch no annotated object. Patches in neither group are
    ignored. Return the share named on the object minus the share named off it.
    """
    raise NotImplementedError()


# ---- W48 -------------------------------------------------------------------------------------------------------------


def letter_free_margin(log_a: np.ndarray, log_b: np.ndarray, yes_is_a: np.ndarray) -> np.ndarray:
    """How much the model prefers "yes", with its taste for a letter averaged out.

    All inputs have shape (trials, 2), where the last axis holds the two answer orders of the same question.
    yes_is_a[i, j] is True when the letter A means yes in order j of trial i. Either order can come first.
    Return (trials,): the mean over both orders of log p(the letter that means yes) - log p(the letter that means no).
    """
    raise NotImplementedError()


def four_cells(margin: np.ndarray, present: np.ndarray, claim: np.ndarray) -> dict[str, float]:
    """Two main effects on the yes-minus-no margin, and their interaction, from an object-by-report table.

    margin: (trials,). present, claim: (trials,) bools, whether the object is there and whether the witness says it
    is there (true or not).
    "image" is the effect of the object being there and "witness" the effect of the witness saying so, each averaged
    over the two levels of the other factor (the four cells count equally even if their sizes differ). "interaction"
    is the witness effect when the object is there minus the witness effect when it isn't.
    """
    raise NotImplementedError()


def induced_errors(
    neutral: np.ndarray, misled: np.ndarray, present: np.ndarray
) -> tuple[float, float]:
    """How often does a false witness break an answer?

    neutral, misled: (trials,) yes-minus-no margins of the same questions without a report and with a false one. The
    model says yes when the margin is above zero. An answer is broken if it was right without the report and is wrong
    with it. Return broken / all trials, then broken / trials that were right without the report (nan if none).
    """
    raise NotImplementedError()


# ---- W49 -------------------------------------------------------------------------------------------------------------


def pair_presence(u: torch.Tensor, marginal: float, both: torch.Tensor | float) -> torch.Tensor:
    """Sample which objects are in each image, with partners co-occurring at a chosen rate.

    u: uniform draws in [0, 1) of shape (..., pairs), one per pair and image. Do not draw more random numbers.
    marginal: probability that any one object is present (0 <= marginal <= 0.5). It must not depend on `both`.
    both: probability that the two objects of a pair are present together, 0 <= both <= marginal. A float, or a tensor
        that broadcasts against u (one level per network).
    Returns a tensor of 0.0 / 1.0 with u's dtype and device, shape (..., 2 * pairs), ordered first and second object
    of pair 0, then of pair 1, and so on. both = 0 means partners are never together.

    One draw per pair is enough: cut [0, 1) into four stretches (both, only the first, only the second, neither). Which
    stretch lies where is up to you.
    """
    raise NotImplementedError()


def added_evidence(logit_fn, base: torch.Tensor, partner: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
    """Measure how much more the partner's pixels move one logit than a control glyph's pixels do.

    Add each glyph's pixels to the target's picture, one glyph at a time, without clipping.
    base, partner, control: (networks, images, pixels). `base` are images holding the target object; `partner` and
        `control` are noise-free stamps of one other glyph each, matched image by image.
    logit_fn: maps (networks, images, pixels) to the target's logit, (networks, images).
    Returns (networks,), the mean over images. Negative means that seeing the partner lowers the target's logit more
    than seeing the control glyph does. A detector that ignores both glyphs gives 0.
    """
    raise NotImplementedError()


def interaction(partner: torch.Tensor, control: torch.Tensor, partner_ref: torch.Tensor, control_ref: torch.Tensor):
    """Extra cost, in one training condition, of showing two partners together.

    Each argument holds logits (worlds, images, 2) of the two objects that are both in the image: partner pairs and
    two-stranger pairs for the condition of interest, then the same two for the reference condition. An object is
    detected when its logit is > 0; an image is missed when at least one of its two objects is not detected.
    The image counts of partner and control tensors may differ.
    Returns (worlds,): (partner miss rate - control miss rate) minus the same difference in the reference condition.
    """
    raise NotImplementedError()


# ---- W50 -------------------------------------------------------------------------------------------------------------


def contrastive_loss(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Symmetric InfoNCE loss between two sets of views.

    a, b: (..., n, d). a[..., i, :] and b[..., i, :] are two views of picture i; any leading axes index independent
    networks. Compare vectors by cosine similarity divided by `temperature`. For each view in a, the right answer among
    the n views in b is the one of the same picture, and likewise for each view in b among those in a. Take the
    cross-entropy (natural log) of both directions, average over the n pictures and over the two directions.

    Returns a tensor of shape (...): one loss per network (a scalar tensor for 2D inputs). Vector lengths must not
    matter, and the gradient has to reach both a and b.
    """
    raise NotImplementedError()


def effective_rank(features: torch.Tensor) -> torch.Tensor:
    """Participation ratio of the principal-axis variances of a cloud of representations.

    features: (..., n, d), n pictures in d dimensions. With v_1..v_d the variances along the principal axes of the cloud,
    the result is (sum v)^2 / sum v^2: 1 when all spread lies on one line, d when it is equal in all directions. Moving,
    rotating or uniformly rescaling the cloud must not change it. Return 0 for a cloud of identical points
    (centre in double precision, or rounding will look like spread).

    Returns shape (...).
    """
    raise NotImplementedError()


def neighbour_scores(
    features: torch.Tensor, shape: torch.Tensor, hue: torch.Tensor, queries: int, k: int = 7
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest neighbours of the first `queries` pictures, and what they share with the query.

    features: (n, d). shape: (n,) integer classes. hue: (n,) radians.
    Remove the mean of all n rows, then rank by cosine similarity. A picture is never its own neighbour.

    Returns (index, same, gap): index (queries, k) integer, nearest first; same: scalar tensor, the fraction of all
    queries*k neighbours with their query's shape; gap: scalar tensor, the angle between neighbour hue and query hue the
    short way round, in degrees (0 to 180), averaged over the same queries*k neighbours.
    """
    raise NotImplementedError()
