"""W16: how much worse than chance is a dictionary's copy of GPT-2's state?

We put the copy in place of the state after 8 blocks and see how far the next-word predictions move.
Then we do the same with random states. The usual random state is as far from the original as the
copy is. Ours is also as long as the copy.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from matplotlib.patches import Arc
from torch import Tensor
from torch.testing import assert_close

from . import course_text
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

WIDTH, SMALL_WIDTH = 24576, 768
OWN, COPY = "GPT-2's own state", "dictionary's copy"
USUAL, CONTROL = "random, same distance", "random, same distance and length"
SWAPPED = "texts where the copy does more damage than along another word's error"
EVERY = 4  # we split the damage at every fourth word, because that takes one run per word
SHOWN, AFTER = 3, 40  # we print one word from each of the first texts, after its first 40 words

Build = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]


def copy_and_control(
    states: Tensor, read: Tensor, threshold: Tensor, write: Tensor, center: Tensor, noise: Tensor
) -> tuple[Tensor, Tensor]:
    """Return two stand-ins for every state. The first is the dictionary's copy. The second is a
    random state that is as far from the original as the copy is, and as long as the copy, with
    lengths measured from `center`. It leaves the state's own direction the way `noise` points.

    `states` and `noise` are [text, word, 768]. `read` and `write` are [feature, 768], `threshold` is
    [feature] and `center` is [768].
    """
    codes = torch.relu((states - center) @ read.T + threshold)
    copy = codes @ write + center
    error = copy - states
    forward = F.normalize(states - center, dim=-1)
    along = (error * forward).sum(-1, keepdim=True) * forward
    sideways = noise - (noise * forward).sum(-1, keepdim=True) * forward
    size = (error - along).norm(dim=-1, keepdim=True)
    return copy, states + along + size * F.normalize(sideways, dim=-1)


def usual_control(states: Tensor, copy: Tensor, noise: Tensor) -> Tensor:
    """A random state as far from the original as the copy is. Nothing else is matched."""
    distance = (copy - states).norm(dim=-1, keepdim=True)
    return states + distance * F.normalize(noise, dim=-1)


# Put a stand-in into GPT-2


def with_start(states: Tensor, new: Tensor) -> Tensor:
    """The beginning-of-text token keeps its own state, which is unlike all others."""
    return torch.cat([states[:, :1], new], dim=1)


def one_word_at_a_time(own: Tensor, earlier: Tensor) -> Tensor:
    """Predict what follows every fourth word from its state in `own`, while the words before it are
    as in `earlier`. Both are [text, 1 + word, 768] and hold the states after 8 blocks.
    """
    kept, resid = [], earlier
    for index in range(dictionaries.BLOCKS, core.LAYERS):
        resid, pair = core.run_block(index, resid)
        kept.append(pair)
    rows = []
    for place in range(1, own.shape[1], EVERY):
        resid = own[:, place : place + 1]
        for index, (key, value) in enumerate(kept, dictionaries.BLOCKS):
            before = key[:, :, :place], value[:, :, :place]
            resid, _ = core.run_block(index, resid, before)
        rows.append(core.lens(resid[:, 0]))
    return torch.stack(rows, dim=1)


class Damage:
    """How far a stand-in moves GPT-2's next-word probabilities, as a KL divergence."""

    def __init__(self, states: Tensor) -> None:
        self.states = states
        self.own = dictionaries.finish(states)[:, 1:].log_softmax(-1)
        self.best = self.own.argmax(-1)

    def compare(self, logits: Tensor, every: int = 1) -> Tensor:
        """One divergence per text, averaged over the words that `logits` holds."""
        own, new = self.own[:, ::every], logits.log_softmax(-1)
        return (own.exp() * (own - new)).sum(-1).mean(1)

    def everywhere(self, new: Tensor) -> tuple[Tensor, Tensor]:
        """Replace all states. Return the divergence per text and the best next words."""
        logits = dictionaries.finish(with_start(self.states, new))[:, 1:]
        return self.compare(logits), logits.argmax(-1)

    def split(self, new: Tensor) -> dict[str, float]:
        """Replace only the word's own state, or only the states of the words before it."""
        new = with_start(self.states, new)
        pairs = {"own state": (new, self.states), "earlier words": (self.states, new)}
        return {
            name: self.compare(one_word_at_a_time(*pair), EVERY).mean().item()
            for name, pair in pairs.items()
        }


# The experiment


def average(values: Tensor) -> dict:
    """The mean over texts, with an interval. One number per text."""
    return {"mean": values.mean().item(), "interval": core.interval(values)}


def shape(states: Tensor, new: Tensor, center: Tensor) -> dict[str, Tensor]:
    """Where each stand-in lies, seen from the dictionary's center. One number per word."""
    forward, arm = F.normalize(states - center, dim=-1), new - center
    along = (arm * forward).sum(-1)
    across = (arm - along[..., None] * forward).norm(dim=-1)
    return {
        "distance": (new - states).norm(dim=-1),
        "length": arm.norm(dim=-1),
        "turn": torch.rad2deg(torch.atan2(across, along)),
        "along": along,
        "across": across,
    }


def stretched(states: Tensor, new: Tensor, center: Tensor) -> Tensor:
    """The same direction from the center, but as long as the original."""
    length = (states - center).norm(dim=-1, keepdim=True)
    return center + length * F.normalize(new - center, dim=-1)


def angle(one: Tensor, other: Tensor, center: Tensor) -> Tensor:
    """How many degrees apart two states are, seen from the center. One number per word."""
    cosine = F.cosine_similarity(one - center, other - center, dim=-1)
    return torch.rad2deg(torch.arccos(cosine.clamp(-1, 1)))


def stand_ins(build: Build, states: Tensor, width: int, noise: Tensor) -> dict[str, Tensor]:
    """The usual control, the better one, and the copy, all as precise as GPT-2's own states."""
    built = build(states, *dictionaries.dictionary(width), noise)
    copy, control = (part.to(states.dtype) for part in built)
    return {USUAL: usual_control(states, copy, noise), CONTROL: control, COPY: copy}


def examples(
    tokens: Tensor, shapes: dict[str, dict[str, Tensor]], best: dict[str, Tensor], apart: Tensor
) -> list[dict]:
    """In each of the first texts, the first word where the copy changes the best next word."""
    tokenizer, _ = core.load()
    words, found = tokens[:, 1:], []
    for text in range(min(SHOWN, len(words))):
        changed = (best[COPY] != best[OWN])[text, AFTER:].nonzero()
        place = AFTER + int(changed[0]) if len(changed) else AFTER
        rows = {
            name: {key: row[key][text, place].item() for key in ("distance", "length", "turn")}
            | {"next word": tokenizer.decode([int(best[name][text, place])])}
            for name, row in shapes.items()
        }
        excerpt = course_text.excerpt(words[text], place, before=9, after=0)
        between = apart[text, place].item()
        found.append({"text": excerpt, "stand-ins": rows, "copy to usual random": between})
    return found


@torch.no_grad()
def experiment(copy_and_control: Build = copy_and_control, texts: int = 12) -> dict:
    """Replace every state after 8 blocks by the dictionary's copy, or by a random state."""
    tokens = course_text.windows(texts)
    states = dictionaries.states_before_dictionary(tokens)
    words, damage = states[:, 1:], Damage(states)
    found = dictionaries.dictionary(WIDTH)
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(words.shape, generator=generator)
    made = stand_ins(copy_and_control, words, WIDTH, noise)
    shapes = {name: shape(words, new, found.center) for name, new in ({OWN: words} | made).items()}
    rows, per_text, best = {}, {}, {OWN: damage.best}
    for name, new in made.items():
        per_text[name], best[name] = damage.everywhere(new)
        rows[name] = {key: value.mean().item() for key, value in shapes[name].items()}
        rows[name]["divergence"] = average(per_text[name])
        rows[name]["next word changes"] = (best[name] != damage.best).float().mean().item()

    # The errors that the copy makes on other words, used as the noise
    errors = (made[COPY] - words).flatten(0, 1)
    other = errors[torch.randperm(len(errors), generator=generator)].view_as(words)
    like_an_error = stand_ins(copy_and_control, words, WIDTH, other)[CONTROL]
    swapped, _ = damage.everywhere(like_an_error)
    apart = angle(made[COPY], made[USUAL], found.center)
    small = stand_ins(copy_and_control, words, SMALL_WIDTH, noise)
    return {
        "texts": texts,
        "words per text": words.shape[1],
        "features": WIDTH,
        "active features": (found.encode(words) > 0).float().sum(-1).mean().item(),
        "length of the state": shapes[OWN]["length"].mean().item(),
        "stand-ins": rows,
        "texts where the copy does more damage than the control": int(
            (per_text[COPY] > per_text[CONTROL]).sum()
        ),
        "control along another word's error": average(swapped),
        SWAPPED: int((per_text[COPY] > swapped).sum()),
        "copy to usual random": apart.mean().item(),
        "all as long as the state": {
            name: average(damage.everywhere(stretched(words, made[name], found.center))[0])
            for name in (CONTROL, COPY)
        },
        "only one part replaced": {name: damage.split(new) for name, new in made.items()},
        "small dictionary": {
            "features": SMALL_WIDTH,
            **{name: average(damage.everywhere(new)[0]) for name, new in small.items()},
        },
        "examples": examples(tokens, shapes, best, apart),
    }


def times(rows: dict, name: str, other: str) -> float:
    return rows[name]["mean"] / rows[other]["mean"]


def closed(rows: dict) -> float:
    """How much of the gap between the usual control and the copy the better control closes."""
    usual, control, copy = (rows[name]["mean"] for name in (USUAL, CONTROL, COPY))
    return (control - usual) / (copy - usual)


def spread(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['mean']:.3f} [{low:.3f}, {high:.3f}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then three words and what GPT-2 expects next."""
    rows, small = result["stand-ins"], result["small dictionary"]
    damage = {name: row["divergence"] for name, row in rows.items()}
    long, split = result["all as long as the state"], result["only one part replaced"]
    lines = [
        (
            f"a dictionary with {result['features']:,} features, "
            f"{result['active features']:.0f} of them on per word"
        ),
        "",
        (
            f"{'every state replaced by':<34}{'distance':>9}{'length':>8}{'turn':>6}"
            f"{'KL divergence':>23}{'next word changes':>19}"
        ),
    ]
    for name, row in rows.items():
        lines.append(
            f"  {name:<32}{row['distance']:>9.0f}{row['length']:>8.0f}{row['turn']:>5.0f}°"
            f"{spread(row['divergence']):>23}{100 * row['next word changes']:>18.0f}%"
        )
    lines += [
        (
            f"  ({result['texts']} texts of {result['words per text']} words, 95% intervals over "
            f"texts. The state itself has length {result['length of the state']:.0f}.)"
        ),
        (
            f"  turn: angle to the state. The copy and the first random state are "
            f"{result['copy to usual random']:.0f}° apart."
        ),
        "",
        (
            f"the copy does {times(damage, COPY, USUAL):.1f} times the damage of a random state at "
            f"the same distance,"
        ),
        (
            f"and {times(damage, COPY, CONTROL):.1f} times that of one at the same distance and "
            f"length (more in {result['texts where the copy does more damage than the control']} "
            f"of {result['texts']} texts)"
        ),
        f"matching the length closes {100 * closed(damage):.0f}% of the gap between the two",
        "",
        f"{'more controls':<34}{'KL divergence':>23}",
        (
            f"  {'along another word' + chr(39) + 's error':<32}"
            f"{spread(result['control along another word' + chr(39) + 's error']):>23}   "
            f"copy worse in {result[SWAPPED]} of {result['texts']} texts"
        ),
        f"  {'control, as long as the state':<32}{spread(long[CONTROL]):>23}",
        (
            f"  {'copy, as long as the state':<32}{spread(long[COPY]):>23}"
            f"   {times(long, COPY, CONTROL):.1f} times the control"
        ),
        "",
        f"{'only one part, every fourth word':<34}{'its own state':>15}{'earlier words':>15}",
        *(
            f"  {name:<32}{row['own state']:>15.3f}{row['earlier words']:>15.3f}"
            for name, row in split.items()
        ),
        "",
        f"{'with ' + str(small['features']) + ' features':<34}{'KL divergence':>23}",
        *(f"  {name:<32}{spread(small[name]):>23}" for name in rows),
        f"  matching the length closes {100 * closed(small):.0f}% of the gap",
        "",
        "three words where the copy changes the best next word, the first such word of each text",
        f"{'':<34}{'distance':>9}{'length':>8}{'turn':>6}   best next word",
    ]
    for shown in result["examples"]:
        lines.append(f"  {shown['text']}")
        for name, row in shown["stand-ins"].items():
            lines.append(
                f"    {name:<30}{row['distance']:>9.0f}{row['length']:>8.0f}{row['turn']:>5.0f}°"
                f"   {row['next word']!r}"
            )
        lines.append(
            f"    the copy and the first random state are {shown['copy to usual random']:.0f}° apart"
        )
    return "\n".join(lines)


LOOKS = {OWN: core.INK, USUAL: core.MUTED, CONTROL: core.BLUE, COPY: core.ORANGE}


def draw(result: dict) -> Figure:
    """Above: where each stand-in lies, seen from the center. Below: how much damage it does."""
    rows, length = result["stand-ins"], result["length of the state"]
    figure, (plane, bars) = plt.subplots(
        2, 1, figsize=(7.6, 6.2), layout="constrained", height_ratios=[1.35, 1]
    )
    distance = rows[COPY]["distance"]
    rim = Arc((length, 0), 2 * distance, 2 * distance, theta1=0, theta2=180, linestyle=(0, (4, 3)))
    rim.set(color=core.MUTED, linewidth=1.2)
    plane.add_patch(rim)
    ends = {OWN: (length, 0.0)}
    ends |= {name: (row["along"], row["across"]) for name, row in rows.items()}
    for name, (along, across) in ends.items():
        color, hollow = LOOKS[name], name == CONTROL  # it can lie on top of the copy
        plane.plot([0, along], [0, across], color=color, linewidth=1.8)
        plane.plot(
            along,
            across,
            "o",
            markersize=15 if hollow else 8,
            markerfacecolor="none" if hollow else color,
            markeredgecolor=color,
            markeredgewidth=2,
        )
    write = partial(plane.annotate, textcoords="offset points", fontweight="bold")
    write(USUAL, ends[USUAL], (10, 7), color=LOOKS[USUAL])
    write(CONTROL, ends[CONTROL], (-12, 14), ha="right", color=LOOKS[CONTROL])
    write(COPY, ends[COPY], (-14, -1), ha="right", color=LOOKS[COPY])
    write(OWN, ends[OWN], (0, -9), ha="center", va="top", color=LOOKS[OWN])
    write("center", (0, 0), (0, -9), ha="center", va="top", color=core.MUTED)
    corner = length + 0.76 * distance, 0.65 * distance
    write(f"{distance:.0f} away", corner, (6, 4), color=core.MUTED, fontweight="normal")
    plane.set_aspect("equal")
    plane.set_xlim(-10, length + distance + 16)
    plane.set_ylim(-11, 1.3 * distance)
    plane.set_axis_off()

    for place, (name, row) in enumerate(reversed(rows.items())):
        mean, (low, high) = row["divergence"]["mean"], row["divergence"]["interval"]
        bars.barh(place, mean, height=0.6, color=LOOKS[name])
        bars.plot([low, high], [place, place], color=core.INK, linewidth=1.5)
        bars.text(high, place, f"  {mean:.2f}", va="center", color=core.INK, fontweight="bold")
    bars.set_yticks(range(len(rows)), list(reversed(rows)))
    bars.set_xlim(0, 1.15 * max(row["divergence"]["interval"][1] for row in rows.values()))
    bars.set_xlabel("Change in GPT-2's predictions (KL divergence)", color=core.MUTED)
    core.style(bars)
    bars.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "Where each stand-in lies, and how much damage it does")


# The check


def check(function: Build) -> None:
    for seed, size in ((0, (2, 3, 6)), (1, (3, 1, 5))):
        check_with(function, seed, size)


def check_with(function: Build, seed: int, size: tuple[int, ...]) -> None:
    generator = torch.Generator().manual_seed(seed)

    def noise(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator)

    width = size[-1]
    center = 2 * noise(width)
    states = center + 3 * noise(*size)
    read, threshold = noise(9, width), noise(9)
    write = F.normalize(noise(9, width), dim=-1)
    given = (states, read, threshold, write, center, noise(*size))
    kept = [part.clone() for part in given]

    answer = function(*given)
    names = ("states", "read", "threshold", "write", "center", "noise")
    for name, now, before in zip(names, given, kept, strict=True):
        assert_close(now, before, msg=f"Your function changed `{name}` itself.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 2, (
        "Return two tensors: the copy, then the control."
    )
    copy, control = (part.double() for part in answer)
    assert copy.shape == size and control.shape == size, (
        "Both answers should have the shape of `states`."
    )
    states, read, threshold, write, center, pushed = (part.double() for part in kept)

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other, atol=1e-4, rtol=1e-4)

    scores = (states - center) @ read.T + threshold
    right = torch.relu(scores) @ write + center
    assert same(copy, right) or not same(control, right), "Return the copy first, then the control."
    wrong = {
        "Subtract the center before you read the features.": (
            torch.relu(states @ read.T + threshold) @ write + center
        ),
        "Add the center back after you write the features.": right - center,
        "Features can't fire with a negative strength. Use a ReLU.": scores @ write + center,
        "Add the thresholds before the ReLU.": (
            torch.relu((states - center) @ read.T) @ write + center
        ),
        "The thresholds are added, not subtracted.": (
            torch.relu(scores - 2 * threshold) @ write + center
        ),
        "Write with the write vectors, not with the read vectors.": (
            torch.relu(scores) @ read + center
        ),
    }
    for message, value in wrong.items():
        assert not same(copy, value), message
    assert same(copy, right), (
        "The copy should be relu((states - center) @ read.T + threshold) @ write + center."
    )

    error, arm = right - states, states - center
    forward = F.normalize(arm, dim=-1)
    along = (error * forward).sum(-1, keepdim=True) * forward
    assert not same(control, right), "The control should be random, not the copy again."
    distance = (control - states).norm(dim=-1), error.norm(dim=-1)
    length = (control - center).norm(dim=-1), (right - center).norm(dim=-1)
    if same(*distance) and not same(*length):
        raise AssertionError(
            "Your control has the right distance but not the right length. Measure lengths from "
            "`center`, and keep the part of the error that lies along the state."
        )
    size_across = (error - along).norm(dim=-1)
    left_out = not same(*length) and same((control - states).norm(dim=-1), size_across)
    assert not left_out, "Don't forget to add `along`, the error's part along the state."
    assert same(*distance), "The control should be as far from each state as that state's copy is."
    assert same(*length), "The control should be as long as the copy, measured from `center`."
    moved = control - states
    sideways = moved - (moved * forward).sum(-1, keepdim=True) * forward
    wanted = pushed - (pushed * forward).sum(-1, keepdim=True) * forward
    assert same(F.normalize(sideways, dim=-1), F.normalize(wanted, dim=-1)), (
        "Away from the state's direction, the control should go where `noise` points."
    )


BROKEN = '''
def broken_copy_and_control(states, read, threshold, write, center, noise):
    codes = torch.relu((states - center) @ read.T + threshold)
    copy = codes @ write + center
    error = copy - states
    forward = F.normalize(states - center, dim=-1)
    along = (error * forward).sum(-1, keepdim=True) * forward
    sideways = noise - (noise * forward).sum(-1, keepdim=True) * forward
    size = (error - along).norm(dim=-1, keepdim=True)
    return copy, states + size * F.normalize(sideways, dim=-1)
'''
BROKEN_RUN = "w16.experiment(copy_and_control=broken_copy_and_control, texts=6)"


if __name__ == "__main__":
    core.command("W16", experiment, summary, draw)
