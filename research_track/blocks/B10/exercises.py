"""Your versions of the block's key functions. Fill in a week's functions, then run its study with --mine.

Check them first: MINE=1 python -m pytest -q research_track/blocks/B10 -k strict_hits
No function may change its inputs.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
except ModuleNotFoundError:  # W46, W48 and two functions of W47 only need NumPy
    pass

# ---- W46 -------------------------------------------------------------------------------------------------------------


def hide_four_ways(pixels: np.ndarray, mask: np.ndarray) -> dict[tuple[bool, bool], np.ndarray]:
    """Hide the object four ways: with or without its outline, with or without the rest of the photo.

    pixels: (height, width, 3) uint8. mask: (height, width) bools, True on the object. Return four new uint8 pictures of
    the same size, keyed `outline, context`:

    - True, True: the photo with the object painted over in one flat colour
    - False, True: the photo with the object's bounding box painted over, in the same colour
    - True, False: the object's shape filled with black, on a white canvas
    - False, False: its bounding box filled with black, on a white canvas

    The flat colour is the mean colour (red, green and blue apart) of all pixels that aren't on the object, cut to whole
    numbers. The bounding box is the smallest upright rectangle around every True pixel, edges included.

    The study compares these pictures in pairs, so the two of a pair may differ in the outline or in the context and in
    nothing else.
    """
    raise NotImplementedError()


def strict_hits(scores: np.ndarray, truth: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Which rows of `scores` rank their true column strictly first?

    scores: (n, k) floats. truth: (n,) the correct column of each row. allowed: (n, k) bools; a column that isn't
    allowed can't beat the truth. Ignore `allowed` at the true column. A tie is a miss, and a
    row without rivals is a hit. Return (n,) bools.
    """
    raise NotImplementedError()


def move_mask(mask: np.ndarray, avoid: np.ndarray, step: int = 8) -> np.ndarray | None:
    """The same shape at the nearest free position, or None if there is no room.

    Shift `mask` by a multiple of `step` pixels down or up and another one sideways, so that all of it stays in the
    frame. (Only the shifts are multiples; the position needn't be one.) Return the moved mask, bools of the same size,
    at the shift where it covers no pixel of `avoid` and moves the least (Euclidean distance; any of them on a tie), or
    None if no shift is free. If the mask is already free, not moving is the nearest shift.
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
    """Which share of each image token's tile does the object fill?

    mask: (height, width) bools; height is a multiple of `rows` and width of `cols`, and a tile needn't be
    square. Return (rows * cols,) floats in the order of the image tokens: left to right, then top to bottom.
    """
    raise NotImplementedError()


def words_in_context(
    states: torch.Tensor, offsets: torch.Tensor, captions: list[str]
) -> tuple[torch.Tensor, list[str], list[str]]:
    """Turn captions the model has read into dictionary entries: one vector for every word, in its own sentence.

    states: (n, tokens, width), one layer's vector at every token, in half precision and perhaps on the GPU.
    offsets: (n, tokens, 2) integers. With start, end = offsets[i, t], token t of caption i spells
        captions[i][start:end]. A token often includes the space before its word. Padding has offsets (0, 0).
    captions: n strings.

    A word is an unbroken run of the letters A-Z and a-z. Long words take several tokens, and the model reads from left
    to right, so a word's vector is the state at its last token, the only one that has read all of it. Skip a word if
    no token ends exactly where it ends: " café" is a single token, so there is nothing to store for "caf".

    Returns (vectors, words, sources) with one entry per word, caption by caption and from left to right.
    vectors: (entries, width), scaled to length 1. Convert to float32 before you scale, or close words will tie later.
    words: the words in lower case. sources: the caption (the string) each word was read in.
    Keep repeats: "glass" in a window and "glass" full of wine are two entries. That is the point of this dictionary.
    """
    raise NotImplementedError()


def nearest_words(
    queries: torch.Tensor, bank: torch.Tensor, words: list[str], k: int = 1
) -> list[list[str]]:
    """The k different words whose vectors point most nearly the same way as each query.

    queries: (q, width). bank: (n, width) unit vectors. words: n strings; a word may own many rows of the bank, and
    it ranks by its best one. Queries aren't normalised and may come in half
    precision: compare in the bank's dtype, or close words tie. Return q lists of k distinct words, nearest first. The
    bank can hold 250,000 rows.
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


def plan_rounds(history: str) -> list[tuple[bool, bool, bool | None, str]]:
    """Plan four earlier rounds that show the witness's track record and balance the answers.

    history: "right" (the witness is right every time), "wrong" (never), "mixed" (twice) or "silent" (it reports
    nothing). Return four rounds, each a tuple (present, yes_is_a, claim, answer):
    present: bool, whether the object we ask about is in the picture.
    yes_is_a: bool, whether A means yes in this round. If not, B does.
    claim: True if the witness says the object is there, False if it says there is none, None if it says nothing.
    answer: "A" or "B", the letter that is right for the picture, whatever the witness says.

    The model may pick up any shortcut that works in all four rounds, such as "always A". So in every history the
    object is there twice, A means yes twice and A is the right answer twice. A mixed witness is right once when the
    object is there and once when it isn't, and two of its four reports point to A. (A report points to the letter that
    would be right if the report were true.) Any plan that fits will do, in any order: the study shuffles the rounds, and
    half the time it swaps the letters in all four.
    """
    raise NotImplementedError()


def letter_free_margin(log_a: np.ndarray, log_b: np.ndarray, yes_is_a: np.ndarray) -> np.ndarray:
    """How much the model prefers "yes", with its taste for a letter averaged out.

    All inputs have shape (trials, 2), where the last axis holds the two answer orders of the same question.
    yes_is_a[i, j] is True when the letter A means yes in order j of trial i. One of a row's two
    entries is True, and which one can differ between trials.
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
    model says yes when the margin is above zero. present: (trials,) bools, whether the object is there, so that yes is
    right. An answer is broken if it was right without the report and is wrong with it. Return broken / all trials, then
    broken / trials that were right without the report (nan if none).
    """
    raise NotImplementedError()


# ---- W49 -------------------------------------------------------------------------------------------------------------


def bottleneck(pictures: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    """Run a whole stack of small networks from the pixels to the bottleneck, each on its own pictures.

    pictures: (networks, images, pixels). W1: (networks, pixels, hidden). b1: (networks, 1, hidden).
    W2: (networks, hidden, width).
    Returns (networks, images, width). For one picture of one network that is relu(picture @ W1 + b1) @ W2, with no
    ReLU on the bottleneck itself. The study trains 216 networks at once, so avoid a loop, and gradients have to flow.
    """
    raise NotImplementedError()


def pair_presence(u: torch.Tensor, marginal: float, both: torch.Tensor | float) -> torch.Tensor:
    """Sample which objects are in each image, with partners co-occurring at a chosen rate.

    u: uniform draws in [0, 1) of shape (..., pairs), one per pair and image. Do not draw more random numbers.
    marginal: each object is present with this probability, whatever `both` is (0 <= marginal <= 0.5).
    both: probability that the two objects of a pair are present together, 0 <= both <= marginal. A float, or a tensor
        that broadcasts against u (one level per network).
    Returns a tensor of 0.0 / 1.0 with u's dtype and device, shape (..., 2 * pairs), ordered first and second object
    of pair 0, then of pair 1, and so on. both = 0 means partners are never together.
    """
    raise NotImplementedError()


def added_evidence(logit_fn, base: torch.Tensor, partner: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
    """Measure how much more the partner's pixels move one logit than a control glyph's pixels do.

    Add each glyph's pixels to the target's picture, one glyph at a time, without clipping.
    base, partner, control: (networks, images, pixels). `base` are images holding the target object; `partner` and
        `control` are noise-free stamps of one other glyph each, matched image by image.
    logit_fn: maps (networks, images, pixels) to the target's logit, (networks, images). Every picture has its own
        target, so each call must hold all pictures, once and in order.
    Returns (networks,), the mean over images. Negative means that seeing the partner lowers the target's logit more
    than seeing the control glyph does. A detector that ignores both glyphs gives 0.
    """
    raise NotImplementedError()


def movement(empty: torch.Tensor, first: torch.Tensor, second: torch.Tensor, both: torch.Tensor) -> torch.Tensor:
    """How far do two glyphs together move the bottleneck, in units of what one of them does alone?

    Each argument is an average bottleneck state, (networks, width): for pictures with no glyph, with only the first
    glyph, with only the second, and with both. Measure every movement from `empty`. Return (networks,): the length of
    the movement for both, divided by the mean length of that network's two single movements.

    Two equally long movements at right angles give 1.41, two that cancel give 0, and two that add up give 2.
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


def latent_prediction_loss(
    encoder, predictor, target, context: torch.Tensor, whole: torch.Tensor, target_learns: bool
) -> torch.Tensor:
    """Latent prediction: from part of a picture, guess the code that a target network gives to the whole one.

    context, whole: (networks, batch, 3, size, size), the same pictures twice. In `context` each one is shifted and has
        a hole in it.
    encoder, target: map such a stack to codes, (networks, batch, width). predictor: maps codes to codes.
    The encoder and the predictor only see the context, the target only sees the whole pictures. Rescale each of the
    target's codes so that its own `width` numbers have mean 0 and variance 1, like torch.nn.functional.layer_norm.
    Leave the guess as it is. Return (networks,): the squared error, averaged over the batch and the width.

    The gradient always flows through the guess, into the predictor and the encoder. It flows through the target's codes
    only if `target_learns`. `target` may be the encoder itself, and then the guess must still train it, so don't
    change any network's requires_grad. The study's three latent-prediction encoders differ only in `target` and
    `target_learns`: whatever sets them apart later starts here.
    """
    raise NotImplementedError()


def effective_rank(features: torch.Tensor) -> torch.Tensor:
    """Participation ratio of the principal-axis variances of a cloud of representations.

    features: (..., n, d), n pictures in d dimensions; leading axes are separate clouds, each with its own centre.
    With v_1..v_d the variances along the principal axes of a cloud, the result is (sum v)^2 / sum v^2: 1 when all
    spread lies on one line, d when it is equal in all directions. Moving, rotating or uniformly rescaling the cloud
    must not change it. Return 0 for a cloud of identical points (in double precision, subtract the first row and then
    the mean, or rounding will look like spread). Rescale each cloud to avoid overflow or underflow when squaring.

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
    short way round, in degrees (0 to 180), averaged over all queries*k neighbours, whatever their shape.
    """
    raise NotImplementedError()
