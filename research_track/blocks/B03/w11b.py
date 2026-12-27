"""W11, second exercise: can the weights tell which coordinate will be a giant?

A later layer multiplies every coordinate of the state by a gain and then applies its weights. We ask
how strongly the layers read each coordinate, without running the model. Then we run it, look for
the largest coordinates and erase some of them.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, texts, w11
from . import gpt2_core as core

MODELS = "GPT-2", "SmolLM2"  # Qwen2.5 and three more need more time, see w11_models
HALF, LATE = 0.5, 0.9  # we read the weights after half of the blocks, and look for giants later
WORDS = 32  # words in each text, as in W11
SHOWN = 3  # how many of the least-read coordinates we print
FEW = 5  # random directions behind each average

Reader = tuple[Tensor, Tensor]


def reading_strength(readers: list[tuple[Tensor, Tensor]]) -> Tensor:
    """How strongly do the later layers read each coordinate of the state? Each reader turns a state
    `x`, `[width]`, into `(gain * x) @ weights`. Make one coordinate larger by 1: the length of the
    change in this output is the reader's strength for that coordinate. Divide a reader's strengths
    by their median, so that 1 is a typical coordinate. Then combine the readers: average their
    squares and take the root. Return `[2, width]`. The first row uses the readers as they are. The
    second is the control: the same weights, with every gain set to 1.

    `readers` holds a gain, `[width]`, and weights, `[width, outputs]`, for each reader.
    """
    rows = []
    for with_gain in (True, False):
        relative = []
        for gain, weights in readers:
            strength = weights.norm(dim=1)
            if with_gain:
                strength = strength * gain.abs()
            relative.append(strength / strength.median())
        rows.append(torch.stack(relative).square().mean(0).sqrt())
    return torch.stack(rows)


Strength = Callable[[list[Reader]], Tensor]


# The readers, from the weights


def later_readers(model: decoders.Decoder, after: int) -> list[Reader]:
    """Every attention layer and MLP after `after` blocks, and the unembedding."""
    found: list[Reader] = []
    for block in model.blocks[after:]:
        part: Any = block
        if model.name == "GPT-2":
            found.append((part.ln_1.weight, part.attn.c_attn.weight))
            found.append((part.ln_2.weight, part.mlp.c_fc.weight))
        else:
            heads, mlp = part.self_attn, part.mlp
            looks = heads.q_proj.weight, heads.k_proj.weight, heads.v_proj.weight
            found.append((part.input_layernorm.weight, torch.cat(looks).T))
            gated = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]).T
            found.append((part.post_attention_layernorm.weight, gated))
    body: Any = model.model
    norm = body.transformer.ln_f if model.name == "GPT-2" else body.model.norm
    vocabulary = body.lm_head.weight
    # A softmax ignores what all scores share, so we take the average word out.
    return [*found, (norm.weight, (vocabulary - vocabulary.mean(0)).T)]


# The states, from a run


def passages(model: decoders.Decoder, words: int = WORDS) -> Tensor:
    """The texts of W11 in this model's own tokens, cut to the same number of them."""
    saved = json.loads((core.HERE / "passages.json").read_text(encoding="utf-8"))
    start = model.encode([""])[0].tolist()
    rows = [start + model.ids(text)[:words] for text in saved]
    return torch.tensor([row for row in rows if len(row) == words + 1])


class Panel:
    """The states after some blocks, and what an edit of the words does to the predictions."""

    def __init__(self, model: decoders.Decoder, tokens: Tensor, after: int) -> None:
        state = model.embed(tokens)
        for index in range(after):
            state = model.run_block(index, state)
        self.model, self.after = model, after
        measured, aside = state[: texts.MEASURED], state[texts.MEASURED :]
        self.start, self.words = measured[:, :1], measured[:, 1:]
        self.aside = aside[:, 1:].flatten(0, 1)
        self.average = self.aside.mean(0)
        self.shares = w11.shares(aside[:, 1:])
        self.before = texts.Baseline(self.predict(self.words))

    def predict(self, words: Tensor) -> Tensor:
        """We never edit the start token."""
        state = torch.cat([self.start, words], dim=1)
        return self.model.lens(self.model.run_from(self.after, state)[:, 1:])

    def measure(self, *edits: Tensor) -> dict:
        """The damage of some edits, averaged over them, then over the texts."""
        per_text = torch.stack([self.before.damage(self.predict(one)) for one in edits]).mean(0)
        moved = torch.stack([(one - self.words).norm(dim=-1).mean() for one in edits])
        return {
            "distance": moved.mean().item(),
            "damage": per_text.mean().item(),
            "interval": core.interval(per_text),
        }

    def pushed(self, edited: Tensor, count: int = FEW) -> list[Tensor]:
        """Move every state as far as an edit moved it, in random directions."""
        distance = (edited - self.words).norm(dim=-1, keepdim=True)
        generator = torch.Generator().manual_seed(0)
        ways = torch.randn(count, self.model.width, generator=generator)
        return [self.words + distance * way / way.norm() for way in ways]

    def two_edits(self, axis: int) -> dict:
        """Erase a coordinate or give it its average over other texts, each next to random pushes
        of the same length."""
        erased, average = self.words.clone(), self.words.clone()
        erased[..., axis], average[..., axis] = 0, self.average[axis]
        return {
            "share": self.shares[axis].item(),
            "average": self.average[axis].item(),
            "spread": self.aside[:, axis].std().item(),
            "erased": self.measure(erased),
            "pushed as far": self.measure(*self.pushed(erased)),
            "set to average": self.measure(average),
            "pushed as far as that": self.measure(*self.pushed(average)),
        }


def gains_alone(readers: list[Reader]) -> Tensor:
    """The simplest guess, `[width]`: the same recipe with nothing but the gains."""
    relative = torch.stack([gain.abs() / gain.abs().median() for gain, _ in readers])
    return relative.square().mean(0).sqrt()


def place(values: Tensor, axis: int, largest: bool = False) -> int:
    """1 for the smallest value, or for the largest one."""
    ahead = values > values[axis] if largest else values < values[axis]
    return int(ahead.sum()) + 1


def least_read(strength: Tensor, shares: dict[str, Tensor], count: int = SHOWN) -> list[dict]:
    """The coordinates that later layers read least, and how large each of them turns out to be."""
    return [
        {
            "axis": axis,
            "strength": strength[0, axis].item(),
            "without gains": strength[1, axis].item(),
            "size": {
                when: {"share": share[axis].item(), "place": place(share, axis, largest=True)}
                for when, share in shares.items()
            },
        }
        for axis in strength[0].argsort()[:count].tolist()
    ]


def largest(strength: Tensor, share: Tensor, count: int = SHOWN) -> list[dict]:
    """The largest coordinates, and how strongly each of them is read."""
    return [
        {
            "axis": axis,
            "share": share[axis].item(),
            "strength": strength[0, axis].item(),
            "place": place(strength[0], axis),
            "place without gains": place(strength[1], axis),
        }
        for axis in share.argsort(descending=True)[:count].tolist()
    ]


def giants_found(strength: Tensor, gains: Tensor, share: Tensor, count: int = SHOWN) -> dict:
    """How many of the largest coordinates are among the least-read ones, by three measures."""
    giants = set(share.argsort(descending=True)[:count].tolist())
    ways = {"gains and weights": strength[0], "gains alone": gains, "weights alone": strength[1]}
    found = {name: values.argsort()[:count].tolist() for name, values in ways.items()}
    return {
        name: {"least read": some, "giants": len(giants & set(some))}
        for name, some in found.items()
    }


def one_change_at_a_time(panel: Panel, axis: int) -> dict:
    """RMSNorm divides a state by its root mean square, then applies the gains. So erasing a giant
    does two things in every later layer: the coordinate is lost, and all others get larger, because
    the divisor shrinks. Do one of the two, in all of these layers.

    This only works late in a model. Here every layer divides by lengths from another run, and with
    many blocks to go, the states can grow without limit."""
    model: Any = panel.model.model
    norms = [
        norm
        for block in panel.model.blocks[panel.after :]
        for norm in (block.input_layernorm, block.post_attention_layernorm)
    ] + [model.model.norm]

    def run(words: Tensor, change: Callable[[int, Tensor, Any], Tensor | None]) -> Tensor:
        def hook(place: int):
            return lambda norm, args, output: change(place, args[0], norm)

        hooks = [norm.register_forward_hook(hook(place)) for place, norm in enumerate(norms)]
        try:
            return panel.predict(words)
        finally:
            for one in hooks:
                one.remove()

    def scales(words: Tensor) -> list[Tensor]:
        """What each RMSNorm multiplies a state by before its gains, computed as the module does:
        in 32 bit, with its epsilon."""
        found: list[Tensor] = []

        def keep(place: int, state: Tensor, norm: Any) -> None:
            energy = state.float().pow(2).mean(-1, keepdim=True)
            found.append(torch.rsqrt(energy + norm.variance_epsilon))

        run(words, keep)
        return found

    erased = panel.words.clone()
    erased[..., axis] = 0
    usual, larger = scales(panel.words), scales(erased)

    def lose(place: int, state: Tensor, norm: Any) -> Tensor:
        return norm.weight * (state * usual[place])

    def enlarge(place: int, state: Tensor, norm: Any) -> Tensor:
        scaled = state * larger[place]
        scaled[..., axis] = (state * usual[place])[..., axis]
        return norm.weight * scaled

    lost, grown = (
        panel.before.damage(run(words, change))
        for words, change in ((erased, lose), (panel.words, enlarge))
    )
    return {
        "the others grow by": (larger[0] / usual[0])[:, 1:].mean().item() - 1,  # in the next layer
        "coordinate lost": {"damage": lost.mean().item(), "interval": core.interval(lost)},
        "others larger": {"damage": grown.mean().item(), "interval": core.interval(grown)},
    }


def erase_giants(panel: Panel, function: Strength, count: int) -> dict:
    """Erase the largest coordinates. Only the readers after the edit see it, so we ask them how
    strongly they read each one."""
    strength = torch.as_tensor(function(later_readers(panel.model, panel.after)))[0]
    result = {}
    for axis in panel.shares.argsort(descending=True)[:count].tolist():
        result[str(axis)] = {
            "strength": strength[axis].item(),
            "place": place(strength, axis),
            **panel.two_edits(axis),
        }
        late = panel.after == panel.model.at_depth(LATE)
        if late and panel.model.name != "GPT-2":  # W11 does this for GPT-2's LayerNorm
            result[str(axis)]["one change at a time"] = one_change_at_a_time(panel, axis)
    return result


def one_model(name: str, function: Strength, edited: int = 1) -> dict:
    """`edited` says how many of the largest coordinates we erase in the middle and late."""
    model = decoders.load(name)
    half, late = model.at_depth(HALF), model.at_depth(LATE)
    readers = later_readers(model, half)
    strength = torch.as_tensor(function(readers)).float()
    tokens = passages(model)
    panels = {f"after {after}": Panel(model, tokens, after) for after in (half, late)}
    shares = {when: panel.shares for when, panel in panels.items()}
    return {
        "blocks": model.layers,
        "coordinates": model.width,
        "read after": half,
        "least read": least_read(strength, shares),
        "next strength": strength[0].sort().values[SHOWN].item(),
        "largest": {when: largest(strength, share) for when, share in shares.items()},
        "giants found": giants_found(strength, gains_alone(readers), shares[f"after {late}"]),
        "edits": {when: erase_giants(panel, function, edited) for when, panel in panels.items()},
        "points": {
            "strength": strength[0].tolist(),
            "percent": (100 * shares[f"after {late}"]).tolist(),
        },
    }


@torch.no_grad()
def experiment(
    reading_strength: Strength = reading_strength, models: Sequence[str] = MODELS
) -> dict:
    """Read the weights, name the coordinates that are read least, then run the model."""
    return {name: one_model(name, reading_strength) for name in models}


# What we print and draw


def show(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['damage']:.1f} [{low:.1f}, {high:.1f}]"


def percent(share: float) -> str:
    return f"{100 * share:.1f}%" if share < 0.1 else f"{100 * share:.0f}%"


def weights_table(name: str, row: dict) -> list[str]:
    """What the weights say about one model, and what a run shows."""
    whens = list(row["least read"][0]["size"])
    lines = [
        (
            f"{name}, {row['coordinates']} coordinates. Reading strength from the weights after "
            f"{row['read after']} of {row['blocks']} blocks (typical = 1)"
        ),
        f"  {'read least':<14}{'strength':>10}{'without gains':>15}"
        + "".join(f"{'size ' + when + ' blocks':>26}" for when in whens),
    ]
    for one in row["least read"]:
        cells = (f"{percent(s['share'])}, number {s['place']}" for s in one["size"].values())
        lines.append(
            f"  {one['axis']:<14}{one['strength']:>10.2f}{one['without gains']:>15.2f}"
            + "".join(f"{cell:>26}" for cell in cells)
        )
    lines.append(f"  the next one has {row['next strength']:.2f}")
    for when, some in row["largest"].items():
        lines.append(f"  largest {when} blocks")
        lines += [
            f"    {one['axis']:<6}{percent(one['share']):>6} of the squared length, strength "
            f"{one['strength']:.2f}, number {one['place']} from the bottom "
            f"({one['place without gains']} without gains)"
            for one in some
        ]
    lines.append(f"  of the {SHOWN} largest late, how many are among the {SHOWN} least read?")
    lines += [
        f"    {f'by {way}':<22}{one['giants']}  (least read: {', '.join(map(str, one['least read']))})"
        for way, one in row["giants found"].items()
    ]
    return lines


def edits_table(row: dict) -> list[str]:
    lines = [
        (
            f"  {'damage':<22}{'strength':>9}{'moved':>7}{'erased':>24}{'random push':>24}"
            f"{'moved':>8}{'set to average':>20}{'random push':>20}"
        )
    ]
    for when, some in row["edits"].items():
        for axis, one in some.items():
            erased, average = one["erased"], one["set to average"]
            lines.append(
                f"  {f'{axis} {when} blocks':<22}{one['strength']:>9.2f}{erased['distance']:>7.1f}"
                f"{show(erased):>24}"
                f"{show(one['pushed as far']):>24}{average['distance']:>8.1f}{show(average):>20}"
                f"{show(one['pushed as far as that']):>20}"
            )
    for when, some in row["edits"].items():
        for axis, one in some.items():
            if parts := one.get("one change at a time"):
                lines.append(
                    f"  {axis} {when} blocks, one change at a time: lost, others as before "
                    f"{show(parts['coordinate lost'])}; kept, others larger "
                    f"{show(parts['others larger'])} (by {percent(parts['the others grow by'])} "
                    f"in the next layer)"
                )
    return lines


def summary(result: dict) -> str:
    """What the weights say and how large the coordinates are. What it costs to erase them comes
    after the second prediction, in `second_summary`."""
    lines = []
    for name, row in result.items():
        lines += [*weights_table(name, row), ""]
    lines.append(
        "size: share of the squared length of the words' states, and its place among all coordinates"
    )
    return "\n".join(lines)


def second_summary(result: dict) -> str:
    """What it costs to erase the largest coordinates, from the same run."""
    lines = []
    for name, row in result.items():
        lines += [name, *edits_table(row), ""]
    lines.append(
        "damage: 100 x KL divergence, over 12 texts. A random push moves every state as far as the "
        "edit before it. strength: here only from the readers after the edit"
    )
    return "\n".join(lines)


def scatter(axis: Any, row: dict, named: Sequence[int]) -> None:
    """One dot per coordinate: how strongly it's read, and how large it is late in the model."""
    strength, share = (torch.tensor(row["points"][key]) for key in ("strength", "percent"))
    axis.plot(strength, share, "o", color=core.BLUE, alpha=0.3, markersize=4, markeredgewidth=0)
    height = 1000.0
    for one in sorted(named, key=lambda one: -share[one].item()):
        x, y = strength[one].item(), share[one].item()
        axis.plot(x, y, "o", color=core.ORANGE, markersize=7, markeredgewidth=0)
        height = min(y, height / 1.7)  # names of close dots go below each other
        axis.annotate(
            str(one),
            (x, y),
            (1.35 * x, height),
            va="center",
            color=core.ORANGE,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": core.ORANGE, "linewidth": 0.8},
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(min(0.12, 0.8 * strength.min().item()), max(3, 1.2 * strength.max().item()))
    axis.set_xticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    axis.set_yticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    axis.set_ylim(0.0007, 170)
    axis.minorticks_off()
    core.style(axis, grid="both")


def draw(result: dict) -> Figure:
    """Every coordinate of each model, with the three largest ones named."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(4.7 * len(result), 4.6), layout="constrained", squeeze=False
    )
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        when, some = list(row["largest"].items())[-1]
        scatter(axis, row, [one["axis"] for one in some])
        axis.set_title(f"{name}, {row['blocks']} blocks", loc="left", fontsize=11)
        note = f"Reading strength after {row['read after']} blocks (typical = 1)"
        axis.set_xlabel(note, color=core.MUTED)
        axis.set_ylabel(f"Share of the squared length {when} blocks (%)", color=core.MUTED)
    return core.titled(figure, "How strongly each coordinate is read, and how large it gets")


# The check


def check(function: Strength) -> None:
    generator = torch.Generator().manual_seed(0)
    signs = torch.tensor([1.0, -1, 1, 1, -1])
    readers = [
        (signs * torch.tensor([0.2, 1.0, 1.5, 1.0, 2.0]), torch.randn(5, 7, generator=generator)),
        (torch.tensor([3.0, 0.5, 1.0, 0.4, 1.0]), 40 * torch.randn(5, 3, generator=generator)),
        (torch.tensor([1.0, 2.0, 0.3, 1.0, 1.1]), torch.randn(5, 11, generator=generator)),
        (torch.tensor([6.0, 1.0, 9.0, 4.0, 0.5]), torch.randn(5, 4, generator=generator)),
    ]
    kept = [(gain.clone(), weights.clone()) for gain, weights in readers]
    answer = function(readers)
    for (gain, weights), (old_gain, old_weights) in zip(readers, kept, strict=True):
        assert torch.equal(gain, old_gain) and torch.equal(weights, old_weights), (
            "Your function changed the readers it got. Work on copies."
        )
    assert isinstance(answer, Tensor) and answer.shape == (2, 5), (
        "Return [2, width]: one number per coordinate, with the gains and without. "
        f"Yours is {list(getattr(answer, 'shape', []))} for 5 coordinates."
    )
    answer = answer.float()

    def right(gained: bool, scaled: bool = True, power: int = 2) -> Tensor:
        found = []
        for gain, weights in readers:
            strength = weights.norm(dim=1) * (gain.abs() if gained else 1)
            found.append(strength / strength.median() if scaled else strength)
        return torch.stack(found).pow(power).mean(0) ** (1 / power)

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other, atol=1e-4, rtol=1e-4)

    assert (answer >= 0).all(), "A strength is a length. A gain can be negative, so take its size."
    assert not same(answer, torch.stack([right(False), right(True)])), (
        "The rows are the other way round. The first one uses the gains."
    )
    assert not same(answer[0], right(False)), (
        "Your first row ignores the gains. A reader multiplies by them before its weights."
    )
    assert not same(answer[0], right(True, scaled=False)), (
        "The second reader has much larger weights, and it drowns the others. Divide each reader's "
        "strengths by their median first."
    )
    assert not same(answer[0], right(True, power=1)), (
        "Combine the readers by the root of the mean square, not by the plain mean."
    )
    assert same(answer[0], right(True)), (
        "Not yet, first row. If coordinate i grows by 1, which numbers change in "
        "`(gain * x) @ weights`, and by how much? Then divide by the reader's median."
    )
    assert same(answer[1], right(False)), (
        "Not yet, second row: the same steps, with every gain set to 1. The median is another one "
        "now, too."
    )


BROKEN = '''
def broken_reading_strength(readers):
    rows = []
    for with_gain in (True, False):
        strengths = []
        for gain, weights in readers:
            strength = weights.norm(dim=1)
            strengths.append(strength * gain.abs() if with_gain else strength)
        # The readers aren't on one scale, so the one with the largest weights decides.
        rows.append(torch.stack(strengths).square().mean(0).sqrt())
    return torch.stack(rows)
'''
BROKEN_RUN = "w11b.experiment(reading_strength=broken_reading_strength)"


if __name__ == "__main__":
    if "--second" in sys.argv:
        print(second_summary(core.readable(experiment())))
    else:
        core.command("W11b", experiment, summary, draw)
