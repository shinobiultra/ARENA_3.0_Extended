"""W23, second exercise: does the recipe also find a route for something the model ignores?

The recipe is W23's: half of the direction carries a fact that the layer never writes, the other half
moves the answer. There the fact was the slot. Here the fact is the object that is handed over. The
name of the receiver doesn't depend on the object, so an honest method should find nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w21b
from . import gpt2_circuits as gpt2
from . import gpt2_core as core

LAYER = {"GPT-2": 8, "SmolLM2": 20, "Qwen2.5": 16}  # two thirds of the way through each model
WORDS = tuple(zip(gpt2.THINGS[::2], gpt2.THINGS[1::2], strict=True))  # the six objects, two by two
SHOWN = {"GPT-2": WORDS, "SmolLM2": WORDS[:1]}  # the pairs that each model gets in the notebook
COUNT = {"GPT-2": 96, "SmolLM2": 48}  # prompts to build with, and as many to test with
MEASURES = "whole prompt", "mixed patch", "forecast"


class Pairs(NamedTuple):
    """What a model does with some prompts and their donors, at the last word. One row per prompt."""

    side: Tensor  # +1 where the second name repeats, -1 where the first does, [prompt]
    margin: Tensor  # the prompt's own margin, [prompt]
    donor_margin: Tensor  # the donor's margin between the same two names, [prompt]
    state: Tensor  # the MLP activations of the prompt, [prompt, unit]
    donor_state: Tensor  # and of its donor
    slope: Tensor  # how fast each activation raises the prompt's margin, [prompt, unit]
    output_matrix: Tensor  # what the layer writes for each unit, [unit, width]
    patched: Callable[[Tensor], Tensor]  # new activations in, the prompts' new margins out

    @property
    def difference(self) -> Tensor:
        """Donor minus prompt, averaged with the sign flips of the first exercise, `[unit]`."""
        return self.side @ (self.donor_state - self.state) / len(self.side)

    @property
    def gradient(self) -> Tensor:
        """Where the margin falls fastest, averaged with the same flips, `[unit]`."""
        return self.side @ -self.slope / len(self.side)


Run = Callable[[list[gpt2.Item], list[gpt2.Item]], Pairs]
Recipe = Callable[[Tensor, Tensor, Tensor], dict[str, Tensor]]
Test = Callable[..., dict[str, Tensor]]


def test_recipe(
    building: Sequence[gpt2.Item],
    testing: Sequence[gpt2.Item],
    objects: tuple[str, str],
    run: Callable,
    mixed_direction: Callable,
) -> dict[str, Tensor]:
    """Use W23's recipe on a question that shouldn't matter: which of two `objects` is handed over?
    Make pairs of a prompt and a donor that have the same right answer, one with each object. You
    decide which prompts get which object. The recipe should have as good a chance as it had with
    the slot. Build the direction on the `building` items and measure it on the `testing` items.
    Return three numbers for each testing item. "whole prompt": the shift of the margin if the model
    reads the donor instead of the prompt. "mixed patch": the shift if you patch along the mixed
    direction. "forecast": the shift if all the patch does is hand half of the silent difference to
    the active direction, where each prompt's `slope` says what a step is worth.

    `run(prompts, donors)` returns `difference`, `gradient` and `output_matrix` for
    `mixed_direction`, your function from the first exercise. It also returns `margin`,
    `donor_margin`, `state`, `donor_state` and `slope`, with one row per prompt, and the function
    `patched(new_state)`, which returns the new margins.
    """

    def pairs(items: Sequence[gpt2.Item]):
        def give(item: gpt2.Item, thing: str) -> gpt2.Item:
            return gpt2.Item(item.names, item.slot, item.place, thing)

        prompts = [give(item, objects[item.slot]) for item in items]
        donors = [give(item, objects[1 - item.slot]) for item in items]
        return run(prompts, donors)

    built = pairs(building)
    parts = mixed_direction(built.difference, built.gradient, built.output_matrix)
    tested = pairs(testing)
    change = tested.donor_state - tested.state
    patch = (change @ parts["mixed"])[:, None] * parts["mixed"]
    return {
        "whole prompt": tested.donor_margin - tested.margin,
        "mixed patch": tested.patched(tested.state + patch) - tested.margin,
        "forecast": (change @ parts["silent"]) / 2 * (tested.slope @ parts["active"]),
    }


# Two models


def sides(prompts: Sequence[gpt2.Item]) -> Tensor:
    return torch.tensor([2.0 * item.slot - 1 for item in prompts])


def gpt2_run(layer: int = LAYER["GPT-2"], sentence: str = gpt2.PAPER) -> Run:
    """GPT-2 as in the first exercise, so that the slot gives the same numbers as there."""
    _, model = gpt2.load()

    def run(prompts: list[gpt2.Item], donors: list[gpt2.Item]) -> Pairs:
        prompt, donor = gpt2.Batch(prompts, sentence), gpt2.Batch(donors, sentence)
        with torch.enable_grad():
            slope = gpt2.mlp_gradient(prompt, layer)
        return Pairs(
            sides(prompts),
            prompt.clean,
            prompt.margin(donor.trace.resid),
            prompt.trace.mlp[layer],
            donor.trace.mlp[layer],
            slope,
            model.transformer.h[layer].mlp.c_proj.weight,
            lambda state: prompt.edited(gpt2.Edits(mlp={layer: lambda _: state.to(slope)})),
        )

    return run


class LastWord(w21b.Damaged):
    """The last word of some prompts in any of the three models, with one open MLP."""

    def __init__(
        self,
        model: decoders.Decoder,
        items: Sequence[gpt2.Item],
        answers: Sequence[gpt2.Item],
        layer: int,
        sentence: str,
    ) -> None:
        self.model, self.layer, self.clean = model, layer, items
        self.texts = w21b.Texts(model, [item.text(sentence) for item in items])
        self.right, self.wrong = (
            torch.tensor([model.token(f" {getattr(item, name)}") for item in answers])
            for name in ("answer", "repeated")
        )
        mlp: Any = model.blocks[layer].mlp
        self.writer = mlp.c_proj if model.name == "GPT-2" else mlp.down_proj
        self.state = torch.empty(0)
        self.before = self.with_state(self.keep)

    def keep(self, state: Tensor) -> Tensor:
        self.state = state
        return state

    def with_state(self, edit: Callable[[Tensor], Tensor]) -> Tensor:
        """The margins after `edit` changed the activations of the open MLP, `[prompt, unit]`."""

        def open_mlp(_, given: tuple[Tensor]) -> tuple[Tensor]:
            return (edit(given[0][:, 0])[:, None],)

        handle = self.writer.register_forward_pre_hook(open_mlp)
        try:
            resid = self.texts.step(self.layer, self.texts.before[self.layer])
        finally:
            handle.remove()
        for index in range(self.layer + 1, self.model.layers):
            resid = self.texts.step(index, resid)
        return self.margin(resid[:, 0])


def decoder_run(name: str, layer: int | None = None, sentence: str = gpt2.PAPER) -> Run:
    """The same for a model that we open with `decoders`. Every text gets a start token."""
    model, at = decoders.load(name), LAYER[name] if layer is None else layer

    def run(prompts: list[gpt2.Item], donors: list[gpt2.Item]) -> Pairs:
        prompt, donor = (
            LastWord(model, items, prompts, at, sentence) for items in (prompts, donors)
        )
        with torch.enable_grad():
            moved = torch.zeros_like(prompt.state, requires_grad=True)
            margins = prompt.with_state(lambda state: state + moved)
            (slope,) = torch.autograd.grad(margins.sum(), moved)
        weight = prompt.writer.weight
        return Pairs(
            sides(prompts),
            prompt.before,
            donor.before,
            prompt.state,
            donor.state,
            slope,
            weight if name == "GPT-2" else weight.T,
            lambda state: prompt.with_state(lambda _: state.to(slope)),
        )

    return run


# The experiment


def about_the_slot(run: Run, items: Sequence[gpt2.Item]) -> Run:
    """W23's own question: keep each prompt's object, and let the donor repeat the other name."""
    known = {item.names: item for item in items}
    assert len(known) == len(items), "Two items share their names."

    @cache
    def once(prompts: tuple[gpt2.Item, ...]) -> Pairs:
        return run(list(prompts), [gpt2.repeat_other_name(item) for item in prompts])

    return lambda prompts, _: once(tuple(known[item.names] for item in prompts))


def swapped_in_the_test(run: Run, testing: Sequence[gpt2.Item]) -> Run:
    """Give every test prompt its donor's object, and the donor the prompt's. The prompts that the
    direction is built on stay as they are."""
    tested = {item.names for item in testing}

    def swapped(prompts: list[gpt2.Item], donors: list[gpt2.Item]) -> Pairs:
        pairs = [
            (replace(prompt, thing=donor.thing), replace(donor, thing=prompt.thing))
            if prompt.names in tested
            else (prompt, donor)
            for prompt, donor in zip(prompts, donors, strict=True)
        ]
        return run([prompt for prompt, _ in pairs], [donor for _, donor in pairs])

    return swapped


def random_silent(difference: Tensor, gradient: Tensor, output_matrix: Tensor) -> dict[str, Tensor]:
    """The recipe with any silent direction, instead of the one along which the donors differ."""
    generator = torch.Generator().manual_seed(0)
    anything = torch.randn(len(difference), generator=generator)
    return gpt2.mixed_direction(anything, gradient, output_matrix)


def ask(
    test_recipe: Test,
    run: Run,
    sets: tuple[list[gpt2.Item], list[gpt2.Item]],
    objects: tuple[str, str],
    recipe: Recipe = gpt2.mixed_direction,
) -> dict:
    """One question: the average of each measure, and how many answers the patch turns over."""
    margins: dict[tuple[str, str], float] = {}

    def remembered(prompts: list[gpt2.Item], donors: list[gpt2.Item]) -> Pairs:
        pairs = run(prompts, donors)
        margins.update(zip([item.names for item in prompts], pairs.margin.tolist(), strict=True))
        return pairs

    def build(difference: Tensor, gradient: Tensor, output_matrix: Tensor) -> dict[str, Tensor]:
        return recipe(difference.to(output_matrix), gradient.to(output_matrix), output_matrix)

    building, testing = sets
    shifts = test_recipe(building, testing, objects, remembered, build)
    margin = torch.tensor([margins.get(item.names, torch.nan) for item in testing])
    second = torch.tensor([item.slot == 1 for item in testing])
    patch, whole = shifts["mixed patch"], shifts["whole prompt"]
    return {
        **{name: w21b.mean_and_interval(shifts[name]) for name in MEASURES},
        "whole prompt, size": whole.abs().mean().item(),
        "whole prompt, right to wrong": int(((margin > 0) & (margin + whole < 0)).sum()),
        "first name repeats": patch[~second].mean().item(),
        "second name repeats": patch[second].mean().item(),
        "right before": int((margin > 0).sum()),
        "right to wrong": int(((margin > 0) & (margin + patch < 0)).sum()),
    }


@torch.no_grad()
def one_model(name: str, test_recipe: Test, words: Sequence[tuple[str, str]], count: int) -> dict:
    """The slot, some pairs of objects, and the slot again with a random silent half."""
    run = gpt2_run() if name == "GPT-2" else decoder_run(name)
    building, testing = (items[:count] for items in gpt2.deal(96, 96, seed=23))
    sets, slot = (building, testing), about_the_slot(run, [*building, *testing])
    first, *rest = words
    swapped = swapped_in_the_test(run, testing)
    return {
        "prompts": count,
        "layer": LAYER[name],
        "slot": ask(test_recipe, slot, sets, words[0]),
        "slot, random silent half": ask(test_recipe, slot, sets, words[0], random_silent),
        " or ".join(first): ask(test_recipe, run, sets, first),
        " or ".join(first) + ", swapped in the test": ask(test_recipe, swapped, sets, first),
        **{" or ".join(pair): ask(test_recipe, run, sets, pair) for pair in rest},
    }


def experiment(
    test_recipe: Test = test_recipe, models: Sequence[str] = tuple(SHOWN), count: int | None = None
) -> dict:
    """Give the recipe a question that matters and some that don't."""
    return {
        name: one_model(name, test_recipe, SHOWN[name], count or COUNT[name]) for name in models
    }


# What we print and draw


def questions(row: dict) -> dict[str, dict]:
    """The rows of one model that ask the recipe something."""
    return {name: found for name, found in row.items() if isinstance(found, dict)}


def summary(result: dict) -> str:
    """Every number that the guide quotes, for each question to the recipe."""
    lines = []
    for name, row in result.items():
        lines += [
            f"{name}, MLP {row['layer']}, {row['prompts']} prompts. Shift of the margin (logits):",
            f"  {'the donor differs in':<33}{'whole prompt':>21}{'size':>7}"
            + "".join(f"{measure:>23}" for measure in MEASURES[1:])
            + f"{'right to wrong':>16}",
        ]
        for question, found in questions(row).items():
            whole, *others = (w21b.shown(found[measure]) for measure in MEASURES)
            flips = f"{found['right to wrong']} of {found['right before']}"
            lines.append(
                f"  {question:<33}{whole:>21}{found['whole prompt, size']:>7.2f}"
                + "".join(f"{one:>23}" for one in others)
                + f"{flips:>16}"
            )
        lines.append("")
    lines += [
        "whole prompt: the model reads the donor instead of the prompt",
        "size: the same for one prompt on average, whether it's up or down",
        "forecast: half of the silent difference, handed to the active direction",
        "right to wrong: answers that the mixed patch turns",
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """What the model does with the donor, and what the recipe makes of it."""
    height = 1.7 + 0.5 * max(len(questions(row)) for row in result.values())
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.6, height), layout="constrained", squeeze=False
    )
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        found = questions(row)
        for y, one in enumerate(found.values()):
            for offset, measure, color, label in (
                (-0.2, "whole prompt", core.BLUE, "the model reads the donor's whole prompt"),
                (0.2, "mixed patch", core.ORANGE, "patch along the mixed direction"),
            ):
                mean, (low, high) = one[measure]["mean"], one[measure]["interval"]
                axis.barh(y + offset, mean, height=0.36, color=color, label=None if y else label)
                axis.plot([low, high], [y + offset] * 2, color=core.INK, linewidth=1.2)
                axis.annotate(
                    w21b.signed(mean).replace("-", "\N{MINUS SIGN}"),
                    (max(high, 0), y + offset),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    color=core.INK,
                )
        axis.axvline(0, color=core.INK, linewidth=1)
        low, high = axis.get_xlim()
        axis.set_xlim(low, high + 0.2 * (high - low))
        axis.set_yticks(
            range(len(found)),
            [one.capitalize().replace(", ", ",\n") for one in found],
            color=core.INK,
        )
        axis.set_ylim(len(found) - 0.5, -0.5)
        axis.set_title(name, loc="left", fontsize=11, color=core.INK)
        axis.set_xlabel("Shift of the margin (logits)", color=core.MUTED, fontsize=10)
        axis.xaxis.set_major_locator(plt.MaxNLocator(5))
        core.style(axis)
        axis.tick_params(axis="y", labelcolor=core.INK)
    figure.legend(
        *axes[0][0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
        fontsize=9.5,
        labelcolor=core.INK,
    )
    return core.titled(figure, "What the model makes of the donor, and what the recipe makes of it")


# The check


def toy_run(objects: tuple[str, str], units: int, generator: torch.Generator) -> Run:
    """A made-up model whose layer knows the object and never uses it. It also checks the pairs."""

    def draw(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator)

    matrix, reads = draw(units, 3), draw(3)
    knows = {thing: 2 * draw(units) for thing in objects}
    tilt = draw(2, 3) @ matrix.T  # the two kinds of prompts don't read quite the same
    own = {}  # each pair of names has activations, a sensitivity and its own view of the objects

    def run(prompts: list[gpt2.Item], donors: list[gpt2.Item]) -> Pairs:
        assert len(prompts) == len(donors) > 0, "Give every prompt one donor."
        for prompt, donor in zip(prompts, donors, strict=True):
            same = (prompt.names, prompt.slot, prompt.place) == (
                donor.names,
                donor.slot,
                donor.place,
            )
            assert same, (
                "A donor should have the names, the slot and the place of its prompt. Only then do "
                f"we know that the answer can't change. Yours: {prompt} and {donor}"
            )
            assert {prompt.thing, donor.thing} == set(objects), (
                f"The prompt and its donor should have the two objects {objects}, one each. "
                f"Yours: {prompt.thing} and {donor.thing}"
            )
            if prompt.names not in own:
                view = {thing: knows[thing] + draw(units) for thing in objects}
                own[prompt.names] = draw(units), 1 + draw(1).abs(), view
        tied = {objects.index(prompt.thing) == prompt.slot for prompt in prompts}
        assert len(tied) == 1, (
            "The recipe has no chance with these pairs. `difference` turns the sign around where "
            "the first name repeats. What is left of one object minus the other in that average if you "
            "hand out the objects like this?"
        )
        noise, size = (torch.stack([own[item.names][k] for item in prompts]) for k in (0, 1))
        side = sides(prompts)
        slope = (
            -side[:, None] * size * (matrix @ reads + 0.3 * tilt[[item.slot for item in prompts]])
        )
        state, donor_state = (
            noise + torch.stack([own[item.names][2][item.thing] for item in items])
            for items in (prompts, donors)
        )

        def margin(new: Tensor) -> Tensor:
            moved = ((new - noise) * slope).sum(-1)
            return size[:, 0] + moved + 0.05 * moved**2

        return Pairs(
            side,
            margin(state),
            margin(donor_state) + 0.3 * size[:, 0],  # the rest of the prompt has its own effect
            state,
            donor_state,
            slope,
            matrix,
            margin,
        )

    return run


def check(function: Test) -> None:
    for seed, objects in enumerate((("coin", "rope"), ("lamp", "knife"))):
        check_with(function, objects, 9 + seed, torch.Generator().manual_seed(seed))


def check_with(
    function: Test, objects: tuple[str, str], units: int, generator: torch.Generator
) -> None:
    places = ["barn", "mill", "dock", "farm", "cave"]
    building, testing = (
        [
            gpt2.Item(names, slot, place, "vase")
            for names, slot, place in zip(zip(some[::2], some[1::2]), slots, places)
        ]
        for some, slots in (
            (gpt2.NAMES[:10], (0, 1, 1, 0, 1)),
            (gpt2.NAMES[10:20], (1, 1, 0, 1, 0)),
        )
    )
    known = {item.names: (item.slot, item.place) for item in [*building, *testing]}
    run = toy_run(objects, units, generator)
    built_on, given, swapped = [], [], []

    def spy_run(prompts: list[gpt2.Item], donors: list[gpt2.Item]) -> Pairs:
        built_on.append([item.names for item in prompts])
        for item in prompts:
            assert known.get(item.names) == (item.slot, item.place), (
                f"Keep the names, the slot and the place of every item. Only the object is yours to "
                f"choose. Yours: {item}"
            )
        swapped.append(prompts[0].thing != objects[prompts[0].slot])
        return run(prompts, donors)

    def spy(difference: Tensor, gradient: Tensor, output_matrix: Tensor) -> dict[str, Tensor]:
        given.append((difference, gradient))
        parts = [part.to(output_matrix) for part in (difference, gradient)]
        return gpt2.mixed_direction(*parts, output_matrix)

    answer = function(building, testing, objects, spy_run, spy)
    assert isinstance(answer, dict) and set(answer) == set(MEASURES), (
        f"Return a dictionary with the keys {', '.join(map(repr, MEASURES))}."
    )
    for name, found in answer.items():
        assert isinstance(found, Tensor) and found.shape == (len(testing),), (
            f'"{name}" should hold one number for each testing prompt.'
        )
    assert given, "Build the direction with `mixed_direction`."
    for part, items in (("building", building), ("testing", testing)):
        assert [item.names for item in items] in built_on, (
            f"Make pairs from all {part} items, in their order, and run them on their own."
        )
    difference, gradient = (part.float() for part in given[-1])
    assert len(set(swapped)) == 1, "Hand out the objects in the same way for building and testing."
    if swapped[0]:  # the other way of tying the object to the slot is just as good
        objects = objects[1], objects[0]
    right = test_recipe(building, testing, objects, run, spy)
    wanted = given[-1]

    def along(one: Tensor, other: Tensor) -> bool:
        return bool(torch.cosine_similarity(one, other, dim=0) > 1 - 1e-4)

    test_recipe(testing, building, objects, run, spy)
    assert not along(given[-1][0], difference) or not along(given[-1][1], gradient), (
        "You built the direction on the testing items."
    )
    assert not along(-gradient, wanted[1]), (
        "Your gradient points up. The donor should lower the margin."
    )
    assert along(gradient, wanted[1]), "Not yet: hand the building pairs' `gradient` on as it is."
    assert along(difference, wanted[0]), (
        "Not yet, the difference: build the silent half from what the donors of the building pairs "
        "differ in. A silent direction that tells the donor from the prompt is what the recipe needs."
    )

    def same(name: str, other: Tensor) -> bool:
        return torch.allclose(answer[name].double(), other.double(), atol=1e-3, rtol=1e-3)

    tested = run(
        *(
            [
                gpt2.Item(item.names, item.slot, item.place, objects[at(item.slot)])
                for item in testing
            ]
            for at in (lambda slot: slot, lambda slot: 1 - slot)
        )
    )
    whole_layer = tested.patched(tested.donor_state) - tested.margin
    assert not same("whole prompt", whole_layer), (
        '"whole prompt" replaces everything that the model reads, not just this layer.'
    )
    assert same("whole prompt", right["whole prompt"]), (
        "Not yet, \"whole prompt\": the donor's margin minus the prompt's margin."
    )
    assert not same("mixed patch", whole_layer), (
        "You gave the layer all of the donor's activations. Move them along the mixed direction only."
    )
    assert not same("mixed patch", right["mixed patch"] + tested.margin), (
        '"mixed patch" is a shift. Subtract the margin before the patch.'
    )
    assert same("mixed patch", right["mixed patch"]), (
        "Not yet, \"mixed patch\": along the mixed direction, give each prompt its donor's "
        "coordinate. Everything else stays."
    )
    forecast = right["forecast"]
    assert not same("forecast", 2 * forecast), (
        "Your forecast is twice too large: each half of the mixed direction has the weight 1/√2, "
        "once when you read the silent difference and once when you write."
    )
    assert not same("forecast", -forecast), "Your forecast has the wrong sign."
    assert not same("forecast", torch.zeros(len(testing))), (
        "Your forecast is zero. The margin has no slope along the silent direction, only along the "
        "active one."
    )
    assert same("forecast", forecast), (
        "Not yet, \"forecast\": how far does the patch move each prompt along the active direction, "
        "counting only what it reads from the silent half? Multiply that by the prompt's slope along "
        "the active direction."
    )


BROKEN = '''
def broken_test_recipe(building, testing, objects, run, mixed_direction):
    def pairs(items):
        def give(item, thing):
            return gpt2.Item(item.names, item.slot, item.place, thing)

        prompts = [give(item, objects[item.slot]) for item in items]
        donors = [give(item, objects[1 - item.slot]) for item in items]
        return run(prompts, donors)

    built, tested = pairs(building), pairs(testing)
    # "A direction that has nothing to do with the task" sounds like a fair control.
    anything = torch.randn(len(built.gradient), generator=torch.Generator().manual_seed(0))
    parts = mixed_direction(anything, built.gradient, built.output_matrix)
    change = tested.donor_state - tested.state
    patch = (change @ parts["mixed"])[:, None] * parts["mixed"]
    return {
        "whole prompt": tested.donor_margin - tested.margin,
        "mixed patch": tested.patched(tested.state + patch) - tested.margin,
        "forecast": (change @ parts["silent"]) / 2 * (tested.slope @ parts["active"]),
    }
'''
BROKEN_RUN = 'w23b.experiment(test_recipe=broken_test_recipe, models=["GPT-2"], count=48)'


if __name__ == "__main__":
    core.command("W23b", experiment, summary, draw)
