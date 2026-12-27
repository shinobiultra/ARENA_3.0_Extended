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
OTHER_DEPTHS = (3, 9, 11)  # we repeat the main comparison here
WORDS = 32  # words we edit and score in each text
FEW = 5  # random directions behind each average
NAMED = {BIG: "447", NEEDED: "64", 373: "373"}

Edits = Callable[[Tensor, int, Tensor], tuple[Tensor, Tensor]]
Predict = Callable[[Tensor], Tensor]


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


def forward(tokens: Tensor, blocks: int = max(OTHER_DEPTHS)) -> list[Tensor]:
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

    def damage(self, words: Tensor, predict: Predict | None = None) -> tuple[Tensor, Tensor]:
        """For each text: 100 times the KL divergence, and how often the best word stays."""
        after = (predict or self.predict)(words)
        kept = after.argmax(-1) == self.before.best
        return self.before.damage(after), kept.float().mean(1)

    def measure(self, *edits: Tensor, predict: Predict | None = None) -> dict:
        """Average over the edits, then over the texts."""
        runs = [self.damage(words, predict) for words in edits]
        damage, kept = (torch.stack(part) for part in zip(*runs, strict=True))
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
    """Erase each of the two largest coordinates, push once, and set 64 to its average."""
    pairs = [matched_edits(panel.words, BIG, one) for one in random_directions(count)]
    needed, _ = matched_edits(panel.words, NEEDED, random_directions(1)[0])
    return {
        "447 erased": panel.measure(pairs[0][0]),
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


def reading(after: int) -> Tensor:
    """How strongly the later readers respond to each coordinate, next to a typical coordinate.

    A reader is an attention layer, an MLP or the unembedding. It first multiplies every coordinate
    by a LayerNorm gain, then applies its weights.
    """
    _, model = core.load()
    readers = []
    for block in model.transformer.h[after:]:
        readers.append(block.ln_1.weight.abs() * block.attn.c_attn.weight.norm(dim=1))
        readers.append(block.ln_2.weight.abs() * block.mlp.c_fc.weight.norm(dim=1))
    vocabulary = model.transformer.wte.weight
    spread = (vocabulary - vocabulary.mean(0)).norm(dim=0)
    readers.append(model.transformer.ln_f.weight.abs() * spread)
    relative = torch.stack([reader / reader.median() for reader in readers])
    return relative.square().mean(0).sqrt()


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


class LayerNorms:
    """Every LayerNorm after the edit, with the choice of what each one divides by."""

    def __init__(self, panel: Panel) -> None:
        _, model = core.load()
        blocks = model.transformer.h[panel.after :]
        self.norms = [norm for block in blocks for norm in (block.ln_1, block.ln_2)]
        self.norms.append(model.transformer.ln_f)
        self.panel = panel

    def spreads(self, words: Tensor) -> list[Tensor]:
        """What each LayerNorm divides by in a normal run."""
        found = []
        self.run(words, lambda place, centred, spread: found.append(spread))
        return found

    def run(self, words: Tensor, scale: Callable[[int, Tensor, Tensor], Tensor | None]) -> Tensor:
        """`scale` gets a layer's number, its centred input and its spread. It may return None."""

        def hook(place: int):
            def replace(norm, args, output):
                centred = args[0] - args[0].mean(-1, keepdim=True)
                spread = (centred.square().mean(-1, keepdim=True) + norm.eps).sqrt()
                scaled = scale(place, centred, spread)
                return None if scaled is None else scaled * norm.weight + norm.bias

            return replace

        hooks = [norm.register_forward_hook(hook(i)) for i, norm in enumerate(self.norms)]
        try:
            return self.panel.predict(words)
        finally:
            for one in hooks:
                one.remove()


def one_change_at_a_time(panel: Panel, matched_edits: Edits) -> dict:
    """Erasing 447 changes what every later LayerNorm passes on in two ways. Do one of them.

    The coordinate is lost. And the spread shrinks, so the other 767 coordinates get larger.
    """
    erased, _ = matched_edits(panel.words, BIG, random_directions(1)[0])
    norms = LayerNorms(panel)
    usual, smaller = norms.spreads(panel.words), norms.spreads(erased)

    def lose(place: int, centred: Tensor, spread: Tensor) -> Tensor:
        return centred / usual[place]

    def enlarge(place: int, centred: Tensor, spread: Tensor) -> Tensor:
        others = centred / smaller[place]
        others[..., BIG] = (centred / usual[place])[..., BIG]
        return others

    return {
        "the others grow by": (usual[0] / smaller[0])[:, 1:].mean().item() - 1,
        "447 lost": panel.measure(erased, predict=lambda words: norms.run(words, lose)),
        "others larger": panel.measure(
            panel.words, predict=lambda words: norms.run(words, enlarge)
        ),
    }


def first_token(panel: Panel, matched_edits: Edits, count: int = 3) -> dict:
    """The same two edits at the beginning-of-text token, and nowhere else."""

    def damage(start: Tensor) -> float:
        after = finish(torch.cat([start, panel.words], dim=1), panel.after)
        return panel.before.damage(after).mean().item()

    pairs = [matched_edits(panel.start, BIG, one) for one in random_directions(count)]
    return {
        "447": panel.start[0, 0, BIG].item(),
        "447 erased": damage(pairs[0][0]),
        "random pushes": [damage(pushed) for _, pushed in pairs],
    }


def short_push(panel: Panel, matched_edits: Edits, strength: float, count: int) -> dict:
    """The random push again, scaled down by how weakly the readers respond to 447."""
    pushed = [matched_edits(panel.words, BIG, one)[1] for one in random_directions(count)]
    return panel.measure(*(panel.words + strength * (one - panel.words) for one in pushed))


def rotation() -> Tensor:
    noise = torch.randn(core.WIDTH, core.WIDTH, generator=torch.Generator().manual_seed(3))
    return torch.linalg.qr(noise)[0]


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
        blocks = AFTER if kept else max(OTHER_DEPTHS)  # the course pages stop here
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
    result["beginning of text"] = first_token(panel, matched_edits)
    result["rotation"] = {
        "largest share before": share.max().item(),
        "largest share after": shares(words @ rotation()).max().item(),
    }
    result["pushes"] = pushes(panel, matched_edits, largest, count)

    strength = reading(AFTER)
    result["reading strength"] = {
        "weakest": {str(axis): strength[axis].item() for axis in strength.argsort()[:4].tolist()},
        "random push, shorter by that factor": short_push(
            panel, matched_edits, strength[BIG].item(), FEW
        ),
    }
    result["length"] = other_way(panel, matched_edits, FEW)
    result["one change at a time"] = one_change_at_a_time(panel, matched_edits)
    result["depths"] = {}
    for after in OTHER_DEPTHS:
        here = Panel(states[after], aside[after], after)
        pairs = [matched_edits(here.words, BIG, one) for one in random_directions(3)]
        result["depths"][str(after)] = {
            "erased": here.measure(pairs[0][0]),
            "random push": here.measure(*(pushed for _, pushed in pairs)),
        }
    result["one state"] = one_state(panel, tokens)
    result["examples"] = examples(panel, tokens, matched_edits)
    return result


# Tables and the figure


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def line(label: str, row: dict) -> str:
    low, high = row["interval"]
    damage = f"{row['damage']:.1f} [{low:.1f}, {high:.1f}]"
    return f"  {label:<36}{row['distance']:>6.1f}{damage:>21}{percent(row['same best word']):>12}"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then a few texts with the best next word."""
    own, pages = result["texts"].values()
    strength, length = result["reading strength"], result["length"]
    alone, start = result["one change at a time"], result["beginning of text"]
    sizes, pushed = result["largest coordinates"], result["pushes"]
    one = result["one state"]
    weakest = ", ".join(f"{axis} {value:.2f}" for axis, value in strength["weakest"].items())
    lowest = min(pushed["random directions"]), min(pushed["other coordinates"].values())
    lines = [
        f"{f'after 6 blocks, {own["count"]} texts':<38}{'moved':>6}{'damage':>21}{'same word':>12}",
        line("447 set to zero", own["447 erased"]),
        line("pushed in a random direction", own["random push"]),
        line("  course pages, 447 set to zero", pages["447 erased"]),
        line("  course pages, random direction", pages["random push"]),
        line("447 doubled", length["447 doubled"]),
        line("random push, back to the old length", length["random push, old length"]),
        line(
            f"random push, {strength['weakest']['447']:.2f} times as far",
            strength["random push, shorter by that factor"],
        ),
        line("447 lost, others as before", alone["447 lost"]),
        line("others larger, 447 as before", alone["others larger"]),
        line("64 set to zero", own["64 erased"]),
        line("64 set to its average", own["64 average"]),
        "(damage: 100 x KL divergence. same word: how often the best next word stays)",
        "",
        (
            f"one push in each direction: 64 does {pushed['eight largest']['64']:.1f}. The lowest of "
            f"{len(pushed['random directions'])} random directions"
        ),
        (
            f"  does {lowest[0]:.1f}, and the lowest of {len(pushed['other coordinates'])} other "
            f"coordinates {lowest[1]:.1f}"
        ),
        f"gain times weights, smallest of 768 (typical = 1): {weakest}",
        f"without 447, LayerNorm multiplies the others by {percent(alone['the others grow by'])} more",
        (
            f"447 holds {percent(sizes['447']['share'])} of the squared length. After a random "
            f"rotation, the most is {100 * result['rotation']['largest share after']:.1f}%"
        ),
        (
            f"64 is {sizes['64']['average']:+.0f} on average, with a spread of "
            f"{sizes['64']['spread']:.0f}"
        ),
        "",
        f"{'447 at other places':<38}{'447 set to zero':>16}{'random pushes':>16}",
        *(
            f"  {f'after {after} blocks':<36}{row['erased']['damage']:>16.1f}"
            f"{row['random push']['damage']:>16.1f}"
            for after, row in result["depths"].items()
        ),
        (
            f"  {f'beginning of text, where 447 is {start["447"]:,.0f}':<36}"
            f"{start['447 erased']:>14.1f}"
            f"{f'{min(start["random pushes"]):.0f} to {max(start["random pushes"]):.0f}':>16}"
        ),
        "",
        (
            f"the state at the last word of {one['text']!r}: 447 is {one['447']:+.0f} "
            f"({percent(one['share of 447'])} of the squared length),"
        ),
        f"  and {one['between -3 and 3']} of 768 are between -3 and 3",
        "",
        f"{'the best next word, in four texts':<48}{'unedited':<13}{'447 erased':<13}random push",
    ]
    for row in result["examples"]:
        text = "..." + " ".join(row["text"].split())
        words = [repr(row[name].strip()) for name in ("unedited", "447 erased", "random push")]
        lines.append(f"  {text:<46}{words[0]:<13}{words[1]:<13}{words[2]}")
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
