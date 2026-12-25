"""W11: does the largest number in GPT-2's state matter most?

After six blocks, one of the 768 coordinates holds about a sixth of the state's squared length. We
erase it, move the states just as far in other directions, and compare the damage.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core
from . import texts

AFTER = 6  # blocks that have run when we edit the state
BIG, NEEDED = 447, 64  # the two largest coordinates after six blocks
OTHER_DEPTHS = (3, 9, 11)
LATE, LATE_AXES = 11, (373, 447, 481)  # after 11 blocks, these three are the largest
WORDS = 32  # words we edit and score in each text
FEW = 5  # random directions behind each average
NAMED = {BIG: "447", NEEDED: "64", 373: "373"}

Edits = Callable[[Tensor, int, Tensor], tuple[Tensor, Tensor]]


def matched_edits(states: Tensor, axis: int, direction: Tensor) -> tuple[Tensor, Tensor]:
    """Edit every state in two ways. First, set coordinate `axis` to zero. Second, start again from
    the unedited states and move each one along `direction`, exactly as far as the first edit moved
    it. Return both edited copies.

    `states` is [text, word, 768] and `direction` is [768], of any length.
    """
    erased = states.clone()
    erased[..., axis] = 0
    distance = (erased - states).norm(dim=-1, keepdim=True)
    return erased, states + distance * direction / direction.norm()


# The model from the edit on


def forward(tokens: Tensor, blocks: int = LATE) -> list[Tensor]:
    """The states before the first block and after each of the first few."""
    states = [core.embed(tokens)]
    for index in range(blocks):
        states.append(core.run_block(index, states[-1])[0])
    return states


def finish(resid: Tensor, after: int) -> Tensor:
    """Run the remaining blocks. Return the scores of the next word, for every word."""
    for index in range(after, core.LAYERS):
        resid, _ = core.run_block(index, resid)
    return core.lens(resid[:, 1:])


class Panel:
    """The states of some texts after a few blocks, and what an edit does to the predictions."""

    def __init__(self, states: Tensor, aside: Tensor, after: int) -> None:
        self.start, self.words = states[:, :1], states[:, 1:]
        self.average = aside[:, 1:].flatten(0, 1).mean(0)
        self.after = after
        self.before = texts.Baseline(self.predict(self.words))

    def predict(self, words: Tensor) -> Tensor:
        """We never edit the beginning-of-text token."""
        return finish(torch.cat([self.start, words], dim=1), self.after)

    def damage(self, words: Tensor) -> tuple[Tensor, Tensor]:
        """For each text: 100 times the KL divergence, and how often the best word stays."""
        after = self.predict(words)
        kept = after.argmax(-1) == self.before.best
        return self.before.damage(after), kept.float().mean(1)

    def measure(self, *edits: Tensor) -> dict:
        """Average over the edits, then over the texts."""
        damage, kept = (torch.stack(part) for part in zip(*map(self.damage, edits), strict=True))
        per_text = damage.mean(0)
        return {
            "distance": sum((e - self.words).norm(dim=-1).mean().item() for e in edits)
            / len(edits),
            "damage": per_text.mean().item(),
            "interval": core.interval(per_text),
            "same best word": kept.mean().item(),
        }

    def with_average(self, axes: Sequence[int]) -> Tensor:
        words, chosen = self.words.clone(), list(axes)
        words[..., chosen] = self.average[chosen]
        return words


def random_directions(count: int, seed: int = 0) -> Tensor:
    return torch.randn(count, core.WIDTH, generator=torch.Generator().manual_seed(seed))


def towards_zero(axis: int, average: Tensor) -> Tensor:
    """The direction that makes one coordinate smaller."""
    return -average[axis].sign() * F.one_hot(torch.tensor(axis), core.WIDTH).float()


def shares(words: Tensor) -> Tensor:
    """How much of the squared length each coordinate holds, over all words together."""
    energy = words.flatten(0, 1).square().mean(0)
    return energy / energy.sum()


def in_model_precision(edits: Edits) -> Edits:
    """GPT-2 runs in single precision, so we cast edits that come back in another one."""

    def cast(states: Tensor, axis: int, direction: Tensor) -> tuple[Tensor, Tensor]:
        erased, pushed = edits(states, axis, direction)
        return erased.to(states.dtype), pushed.to(states.dtype)

    return cast


# The experiment, part by part


def main_edits(panel: Panel, matched_edits: Edits, count: int) -> dict:
    """Erase each of the two largest coordinates, or replace it by its average. Push once."""
    pairs = [matched_edits(panel.words, BIG, one) for one in random_directions(count)]
    needed, _ = matched_edits(panel.words, NEEDED, random_directions(1)[0])
    return {
        "447 erased": panel.measure(pairs[0][0]),
        "447 average": panel.measure(panel.with_average([BIG])),
        "random push": panel.measure(*(pushed for _, pushed in pairs)),
        "64 erased": panel.measure(needed),
        "64 average": panel.measure(panel.with_average([NEEDED])),
    }


def pushes(panel: Panel, matched_edits: Edits, largest: list[int], count: int) -> dict:
    """Move every state as far as erasing 447 does, along one direction after another."""
    generator = torch.Generator().manual_seed(1)
    shuffled = torch.randperm(core.WIDTH, generator=generator).tolist()
    others = [axis for axis in shuffled if axis not in largest][:count]

    def damage(direction: Tensor) -> float:
        return panel.damage(matched_edits(panel.words, BIG, direction)[1])[0].mean().item()

    def along(axes: list[int]) -> dict:
        return {str(axis): damage(towards_zero(axis, panel.average)) for axis in axes}

    return {
        "eight largest": along(largest),
        "other coordinates": along(others),
        "random directions": [damage(one) for one in random_directions(count, seed=2)],
    }


def reading(after: int) -> dict[str, Tensor]:
    """How strongly the later readers respond to each coordinate, next to a typical coordinate.

    A reader is an attention layer, an MLP or the unembedding. It first multiplies every coordinate
    by a LayerNorm gain, then applies its weights.
    """
    _, model = core.load()
    readers = []
    for block in model.transformer.h[after:]:
        readers.append((block.ln_1.weight, block.attn.c_attn.weight.norm(dim=1)))
        readers.append((block.ln_2.weight, block.mlp.c_fc.weight.norm(dim=1)))
    vocabulary = model.transformer.wte.weight
    readers.append((model.transformer.ln_f.weight, (vocabulary - vocabulary.mean(0)).norm(dim=0)))

    def typical(rows: list[Tensor]) -> Tensor:
        relative = torch.stack([row / row.median() for row in rows])
        return relative.square().mean(0).sqrt()

    return {
        "gain": typical([gain.abs() for gain, _ in readers]),
        "weights": typical([weights for _, weights in readers]),
        "both": typical([gain.abs() * weights for gain, weights in readers]),
    }


def other_way(panel: Panel, matched_edits: Edits, count: int) -> dict:
    """Is it the length? Erasing 447 makes a state shorter, and a random push makes it longer.

    So we also double 447, and we scale randomly pushed states back to the length they had.
    """
    pairs = [matched_edits(panel.words, BIG, one) for one in random_directions(count)]
    length = panel.words.norm(dim=-1, keepdim=True)
    rescaled = (pushed * length / pushed.norm(dim=-1, keepdim=True) for _, pushed in pairs)
    return {
        "447 doubled": panel.measure(2 * panel.words - pairs[0][0]),
        "random push, old length": panel.measure(*rescaled),
    }


def next_layer(panel: Panel, matched_edits: Edits) -> dict:
    """What erasing 447 changes in the next attention layer's queries, keys and values.

    LayerNorm divides by the state's spread, so the other 767 coordinates change as well. We report
    root mean squares.
    """
    block = core.load()[1].transformer.h[panel.after]
    erased, _ = matched_edits(panel.words, BIG, random_directions(1)[0])
    change = block.ln_1(erased) - block.ln_1(panel.words)
    own = change * F.one_hot(torch.tensor(BIG), core.WIDTH)

    def size(part: Tensor) -> float:
        return (part @ block.attn.c_attn.weight).square().mean().sqrt().item()

    return {
        "in total": size(change),
        "through 447": size(own),
        "through the others": size(change - own),
        "the others grow by": (panel.words.std(-1) / erased.std(-1)).mean().item() - 1,
    }


def short_push(panel: Panel, matched_edits: Edits, strength: float, count: int) -> dict:
    """The random push again, scaled down by how weakly the readers respond to 447."""
    pushed = [matched_edits(panel.words, BIG, one)[1] for one in random_directions(count)]
    return panel.measure(*(panel.words + strength * (one - panel.words) for one in pushed))


def three_coordinates(panel: Panel, words: Tensor, tokens: Tensor, count: int) -> dict:
    """Late in the model, erase the three largest coordinates at once."""
    axes = list(LATE_AXES)
    erased = panel.words.clone()
    erased[..., axes] = 0
    distance = (erased - panel.words).norm(dim=-1, keepdim=True)
    pushed = [panel.words + distance * one / one.norm() for one in random_directions(count)]
    share = shares(words)
    return {
        "largest": sorted(share.topk(len(axes)).indices.tolist()),
        "share": share[axes].sum().item(),
        "erased": panel.measure(erased),
        "average": panel.measure(panel.with_average(axes)),
        "random push": panel.measure(*pushed),
        "cosine": cosines(words, tokens, axes),
    }


def rotation() -> Tensor:
    noise = torch.randn(core.WIDTH, core.WIDTH, generator=torch.Generator().manual_seed(3))
    return torch.linalg.qr(noise)[0]


def cosines(words: Tensor, tokens: Tensor, axes: list[int], count: int = 4000) -> dict:
    """The average cosine between two different words from two different texts."""
    generator = torch.Generator().manual_seed(4)
    length = words.shape[1]
    first, second = torch.randint(words.shape[0] * length, (2, count), generator=generator)
    names = tokens.flatten()
    keep = (first // length != second // length) & (names[first] != names[second])
    flat = words.flatten(0, 1)

    def average(states: Tensor, dropped: list[int]) -> float:
        states = states.clone()
        states[:, dropped] = 0
        return torch.cosine_similarity(states[first[keep]], states[second[keep]]).mean().item()

    turned = flat @ rotation()
    top = turned.square().mean(0).topk(len(axes)).indices.tolist()
    return {
        "pairs": int(keep.sum()),
        "all coordinates": average(flat, []),
        "without the three": average(flat, axes),
        "rotated, without its three largest": average(turned, top),
    }


def examples(panel: Panel, tokens: Tensor, matched_edits: Edits, count: int = 4) -> list[dict]:
    """In a few texts, the first place where the random push changes the best next word."""
    tokenizer, _ = core.load()
    erased, pushed = matched_edits(panel.words, BIG, random_directions(1)[0])
    best = {
        "unedited": panel.before.best,
        "447 erased": panel.predict(erased).argmax(-1),
        "random push": panel.predict(pushed).argmax(-1),
    }
    found = []
    for row, changed in enumerate(best["unedited"] != best["random push"]):
        places = [place for place in changed.nonzero().flatten().tolist() if place >= 9]
        if places and len(found) < count:
            text = tokenizer.decode(tokens[row, places[0] - 6 : places[0] + 2])
            words = {name: tokenizer.decode([int(b[row, places[0]])]) for name, b in best.items()}
            found.append({"text": text, **words})
    return found


def one_state(panel: Panel, tokens: Tensor, row: int = 2, words: int = 5) -> dict:
    """One word of one text, with the numbers in its state."""
    tokenizer, _ = core.load()
    state = panel.words[row, words - 1]
    return {
        "text": tokenizer.decode(tokens[row, 1 : words + 1]),
        "447": state[BIG].item(),
        "share of 447": (state[BIG].square() / state.square().sum()).item(),
        "64": state[NEEDED].item(),
        "between -3 and 3": int((state.abs() < 3).sum()),
    }


@torch.no_grad()
def experiment(matched_edits: Edits = matched_edits, count: int = 25) -> dict:
    """Erase the largest coordinate, and push every state as far along other directions."""
    matched_edits = in_model_precision(matched_edits)
    result: dict = {"after block": AFTER, "words per text": WORDS, "texts": {}}
    kept = {}
    for name, source in (("GPT-2's own", texts.passages()), ("course pages", texts.course_pages())):
        tokens = source.measured[:, : WORDS + 1]
        blocks = AFTER if kept else LATE  # the course pages stop here
        states, aside = forward(tokens, blocks), forward(source.aside, blocks)
        kept[name] = tokens, states, aside
        panel = Panel(states[AFTER], aside[AFTER], AFTER)
        result["texts"][name] = {"count": len(tokens), **main_edits(panel, matched_edits, FEW)}

    tokens, states, aside = kept["GPT-2's own"]
    panel = Panel(states[AFTER], aside[AFTER], AFTER)
    words = aside[AFTER][:, 1:]
    share = shares(words)
    largest = share.topk(8).indices.tolist()
    result["largest coordinates"] = {
        str(axis): {
            "share": share[axis].item(),
            "average": words[..., axis].mean().item(),
            "spread": words[..., axis].std().item(),
        }
        for axis in largest
    }
    result["447 at the beginning-of-text token"] = states[AFTER][0, 0, BIG].item()
    result["rotation"] = {
        "largest share before": share.max().item(),
        "largest share after": shares(words @ rotation()).max().item(),
    }
    result["pushes"] = pushes(panel, matched_edits, largest, count)

    strength = reading(AFTER)
    weakest = strength["both"].argsort().tolist()
    result["reading strength"] = {
        "weakest": {str(axis): strength["both"][axis].item() for axis in weakest[:4]},
        "447": {part: values[BIG].item() for part, values in strength.items()},
        "64": {part: values[NEEDED].item() for part, values in strength.items()},
        "random push, shorter by that factor": short_push(
            panel, matched_edits, strength["both"][BIG].item(), FEW
        ),
    }
    result["length"] = other_way(panel, matched_edits, FEW)
    result["next attention layer"] = next_layer(panel, matched_edits)
    result["depths"] = {}
    for after in OTHER_DEPTHS:
        here = Panel(states[after], aside[after], after)
        pairs = [matched_edits(here.words, BIG, one) for one in random_directions(3)]
        result["depths"][str(after)] = {
            "erased": here.measure(pairs[0][0]),
            "random push": here.measure(*(pushed for _, pushed in pairs)),
        }
    late = Panel(states[LATE], aside[LATE], LATE)
    names = texts.passages().aside[:, 1:]
    result["three coordinates"] = three_coordinates(late, aside[LATE][:, 1:], names, FEW)
    result["one state"] = one_state(panel, tokens)
    result["examples"] = examples(panel, tokens, matched_edits)
    return result


# Tables and the figure


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def cells(row: dict) -> str:
    low, high = row["interval"]
    damage = f"{row['damage']:.1f} [{low:.1f}, {high:.1f}]"
    return f"{row['distance']:>8.1f}{damage:>21}{percent(row['same best word']):>12}"


def middle(values: Sequence[float]) -> float:
    ordered = sorted(values)
    half = len(ordered) // 2
    return (ordered[half] + ordered[~half]) / 2


def summary(result: dict) -> str:
    """Every number that the guide quotes, then a few texts with the best next word."""
    head = f"{'moved':>8}{'damage':>21}{'same word':>12}"
    lines = []
    for name, row in result["texts"].items():
        lines.append(f"{f'{name}, {row["count"]} texts':<34}{head}")
        labels = {
            "447 erased": "447 set to zero",
            "447 average": "447 set to its average",
            "random push": "pushed in a random direction",
            "64 erased": "64 set to zero",
            "64 average": "64 set to its average",
        }
        lines += [f"  {label:<32}{cells(row[key])}" for key, label in labels.items()]
        lines.append("")
    lines[-1] = "(damage: 100 x KL divergence. same word: how often the best next word stays)"

    lines += ["", f"{'largest after 6 blocks':<24}{'share':>7}{'average':>9}{'spread':>8}"]
    for axis, row in result["largest coordinates"].items():
        lines.append(
            f"  {axis:<22}{percent(row['share']):>7}{row['average']:>+9.0f}{row['spread']:>8.0f}"
        )
    turned = result["rotation"]
    lines += [
        (
            f"largest share {percent(turned['largest share before'])}, after a random rotation "
            f"{100 * turned['largest share after']:.1f}%"
        ),
        f"447 at the beginning-of-text token {result['447 at the beginning-of-text token']:,.0f}",
    ]

    lines += [
        "",
        f"{'damage of one push, by direction':<34}{'number':>7}{'lowest':>8}{'middle':>8}",
    ]
    pushed = result["pushes"]
    for name, row in pushed.items():
        values = list(row.values()) if isinstance(row, dict) else row
        lines.append(f"  {name:<32}{len(values):>7}{min(values):>8.1f}{middle(values):>8.1f}")
    named = ", ".join(f"{axis} {value:.1f}" for axis, value in pushed["eight largest"].items())
    lines.append(f"  the eight largest: {named}")

    strength = result["reading strength"]
    weakest = ", ".join(f"{axis} {value:.2f}" for axis, value in strength["weakest"].items())
    lines += ["", f"read most weakly by the later blocks (typical = 1): {weakest}"]
    for axis in (str(BIG), str(NEEDED)):
        parts = ", ".join(f"{part} {value:.2f}" for part, value in strength[axis].items())
        lines.append(f"  {axis}: {parts}")
    short = strength["random push, shorter by that factor"]
    lines.append(f"  random push, {strength['447']['both']:.2f} times as far:  {cells(short)}")

    lines += ["", f"{'is it the length?':<34}{head}"]
    lines += [f"  {label:<32}{cells(row)}" for label, row in result["length"].items()]
    layer = result["next attention layer"]
    lines += [
        "",
        (
            f"erasing 447 makes every other coordinate {percent(layer['the others grow by'])} "
            f"larger after LayerNorm"
        ),
        "  change in the next queries, keys and values (root mean square)",
        "    "
        + ", ".join(f"{name} {layer[name]:.2f}" for name in layer if name != "the others grow by"),
    ]

    lines += ["", f"{'447 at other depths':<34}{head}"]
    for after, row in result["depths"].items():
        lines.append(f"  {f'after {after} blocks, erased':<32}{cells(row['erased'])}")
        lines.append(f"  {f'after {after} blocks, random push':<32}{cells(row['random push'])}")

    late = result["three coordinates"]
    axes = ", ".join(map(str, LATE_AXES))
    lines += [
        "",
        f"after {LATE} blocks, {axes} hold {percent(late['share'])} of the squared length",
        *(f"  {f'all three, {key}':<32}{cells(late[key])}" for key in ("erased", "average")),
        f"  {'as far, random direction':<32}{cells(late['random push'])}",
    ]
    cosine = late["cosine"]
    lines.append(f"cosine between two different words ({cosine['pairs']:,} pairs)")
    lines += [f"  {name:<36}{cosine[name]:.2f}" for name in list(cosine)[1:]]

    one = result["one state"]
    lines += [
        "",
        (
            f"the state at the last word of {one['text']!r}: 447 is {one['447']:+.0f} "
            f"({percent(one['share of 447'])} of the squared length), 64 is {one['64']:+.0f}, "
            f"and {one['between -3 and 3']} of 768 are between -3 and 3"
        ),
    ]
    lines += [
        "",
        "each text's first place, from the tenth word on, where the push changes the best word",
    ]
    lines.append(f"  {'':<50}{'unedited':<13}{'447 erased':<13}random push")
    for row in result["examples"]:
        text = "..." + " ".join(row["text"].split())
        words = [repr(row[name].strip()) for name in ("unedited", "447 erased", "random push")]
        lines.append(f"  {text:<50}{words[0]:<13}{words[1]:<13}{words[2]}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One dot per direction. All dots of a run come from the same rule for how far to push."""
    pushed = result["pushes"]
    rows = {
        "One of the eight\nlargest coordinates": pushed["eight largest"],
        f"One of {len(pushed['other coordinates'])} other\ncoordinates": pushed[
            "other coordinates"
        ],
        "A random direction": dict(enumerate(pushed["random directions"])),
    }
    smallest = min(value for row in rows.values() for value in row.values())
    left = max(0.02, min(0.2, smallest / 1.6))
    figure, axis = plt.subplots(figsize=(8.4, 3.9), layout="constrained")
    for y, row in enumerate(rows.values()):
        for index, (name, value) in enumerate(row.items()):
            big = y == 0 and int(name) in NAMED
            color = core.ORANGE if big and int(name) == BIG else core.BLUE
            up = 0 if y == 0 else ((index * 7) % 11 - 5) / 22
            axis.plot(
                max(value, 1.2 * left),
                y + up,
                "o",
                markersize=11 if big else 7,
                color=color,
                alpha=1 if big else 0.45,
                markeredgewidth=0,
            )
            if big:
                axis.annotate(
                    NAMED[int(name)],
                    (max(value, 1.2 * left), y),
                    (0, 9),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    fontweight="bold",
                )
    axis.set_xscale("log")
    axis.set_xlim(left, 200)
    axis.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    axis.set_yticks(range(len(rows)), list(rows))
    axis.set_ylim(len(rows) - 0.55, -0.6)
    axis.set_xlabel("Damage to the next-word predictions (100 × KL, log scale)", color=core.MUTED)
    core.style(axis)
    axis.minorticks_off()
    axis.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "Damage from pushing every state along one direction")


def check(function: Edits) -> None:
    """Five made-up coordinates, with one axis and then another."""
    for axis in (1, 3):
        check_axis(function, axis)


def check_axis(function: Edits, axis: int) -> None:
    generator = torch.Generator().manual_seed(0)
    states = torch.randn(2, 3, 5, generator=generator)
    direction = torch.tensor([3.0, -1.0, 0.5, 2.0, 1.0])
    kept = states.clone(), direction.clone()
    answer = function(states, axis, direction)
    assert_close(states, kept[0], msg="Your function changed `states` itself. Clone it first.")
    assert_close(direction, kept[1], msg="Your function changed `direction` itself.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 2, (
        "Return two tensors: the states with the coordinate erased, then the pushed states."
    )
    erased, pushed = (one.float() for one in answer)
    assert erased.shape == pushed.shape == states.shape, "Both copies keep the shape of `states`."
    elsewhere, zero = states.clone(), states.clone()
    elsewhere[..., 1], zero[..., axis] = 0, 0
    assert axis == 1 or not torch.allclose(erased, elsewhere), (
        "Use `axis` as it is given, and don't fix it in the function."
    )
    assert_close(erased, zero, msg="The first copy should differ only in `axis`, which is zero.")

    unit = direction / direction.norm()
    other = direction.clone()
    other[axis] = 0
    distance = states[..., axis : axis + 1].abs()
    mistakes = {
        "You removed what each state has along `direction`. That moves it a different distance "
        "from the first edit. Move it by the first edit's distance.": states
        - (states @ unit)[..., None] * unit,
        "Divide `direction` by its length, or the push gets longer with it.": states
        + distance * direction,
        "Move along all of `direction`, also in coordinate `axis`.": states
        + distance * other / other.norm(),
        "Every word has its own distance. Don't average over words.": states
        + distance.mean() * unit,
        "Push the original states, not the ones with the coordinate erased.": zero
        + distance * unit,
        "A distance is never negative. Some coordinates are.": states
        + states[..., axis : axis + 1] * unit,
        "Move along `direction`, not against it.": states - distance * unit,
    }
    for message, wrong in mistakes.items():
        assert not torch.allclose(pushed, wrong, atol=1e-4), message
    message = "The second copy should be `states` plus the first edit's distance along `direction`."
    assert_close(pushed, states + distance * unit, atol=1e-4, rtol=1e-4, msg=message)


BROKEN = '''
def broken_matched_edits(states, axis, direction):
    erased = states.clone()
    erased[..., axis] = 0
    unit = direction / direction.norm()
    along = (states @ unit)[..., None]
    return erased, states - along * unit  # erase the random direction too
'''
BROKEN_RUN = "w11.experiment(matched_edits=broken_matched_edits, count=12)"


if __name__ == "__main__":
    core.command("W11", experiment, summary, draw)
