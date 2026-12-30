"""Check W23's second exercise against wrong answers, the stock models and its saved results."""

import dataclasses
import inspect
import random
from textwrap import dedent
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt
from torch.testing import assert_close

from . import decoders, w23_models, w23b
from . import gpt2_circuits as gpt2


@pytest.fixture(scope="module", params=list(w23b.SHOWN))
def model(request):
    try:
        return decoders.load(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def broken():
    namespace = {"torch": torch, "gpt2": gpt2}
    exec(dedent(w23b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_test_recipe"]


# The exercise


def one_by_one(building, testing, objects, run, mixed_direction):
    """The same numbers, one prompt after the other."""

    def single(item):
        first = gpt2.Item(item.names, item.slot, item.place, objects[item.slot])
        second = gpt2.Item(item.names, item.slot, item.place, objects[not item.slot])
        return first, second

    built = run(*map(list, zip(*map(single, building), strict=True)))
    parts = mixed_direction(built.difference, built.gradient, built.output_matrix)
    tested = run(*map(list, zip(*map(single, testing), strict=True)))
    moved, forecast = tested.state.clone(), torch.zeros(len(testing))
    for row, (old, new) in enumerate(zip(tested.state, tested.donor_state, strict=True)):
        moved[row] += ((new - old) @ parts["mixed"]) * parts["mixed"]
        push = 0.5 * (new - old) @ parts["silent"]
        forecast[row] = push * (parts["active"] @ tested.slope[row])
    return {
        "forecast": forecast,
        "mixed patch": tested.patched(moved) - tested.margin,
        "whole prompt": tested.donor_margin - tested.margin,
    }


def changed(*replacements):
    """The right answer with some of its code changed: old, new, old, new, ..."""
    source = inspect.getsource(w23b.test_recipe)
    for old, new in zip(replacements[::2], replacements[1::2], strict=True):
        assert source.count(old) == 1
        source = source.replace(old, new)
    namespace = {**vars(w23b), "random": random}
    exec(source, namespace)  # noqa: S102
    return namespace["test_recipe"]


THE_OTHER_WAY = changed("return run(prompts, donors)", "return run(donors, prompts)")


def in_double(building, testing, objects, run, mixed_direction):
    def precise(prompts, donors):
        pairs = run(prompts, donors)
        return pairs._replace(
            **{
                name: value.double()
                for name, value in pairs._asdict().items()
                if isinstance(value, torch.Tensor)
            }
        )

    return w23b.test_recipe(building, testing, objects, precise, mixed_direction)


@pytest.mark.parametrize("answer", [w23b.test_recipe, one_by_one, THE_OTHER_WAY, in_double])
def test_check_accepts_correct_answers(answer):
    w23b.check(answer)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Not yet, the difference"),
        (changed("objects[item.slot]", "objects[0]"), "the two objects"),
        (changed("[item.slot]", "[0]", "[1 - item.slot]", "[1]"), "both slots contribute"),
        (
            changed(
                "tested = pairs(testing)", "objects = objects[::-1]\n    tested = pairs(testing)"
            ),
            "same way for building and testing",
        ),
        (changed("built = pairs(building)", "built = pairs(testing)"), "all building items"),
        (changed("item.place, thing)", "building[0].place, thing)"), "Keep the names, the slot"),
        (
            changed(
                "parts = mixed_direction(built.difference, built.gradient",
                "tested = pairs(testing)\n    "
                "parts = mixed_direction(tested.difference, tested.gradient",
            ),
            "testing items",
        ),
        (changed("built.gradient, ", "-built.gradient, "), "points up"),
        (
            changed("tested.donor_margin - ", "tested.patched(tested.donor_state) - "),
            "just this layer",
        ),
        (changed("tested.donor_margin - ", "tested.margin - "), "donor's margin minus"),
        (changed("tested.state + patch", "tested.donor_state"), "all of the donor's activations"),
        (changed("tested.state + patch) - tested.margin", "tested.state + patch)"), "is a shift"),
        (
            changed(
                "tested.patched(tested.state + patch) - tested.margin",
                "(patch * tested.slope).sum(-1)",
            ),
            "along the mixed direction",
        ),
        (changed(" / 2 * ", " * "), "twice too large"),
        (changed('@ parts["silent"]) / 2', '@ -parts["silent"]) / 2'), "wrong sign"),
        (
            changed('(tested.slope @ parts["active"])', '(tested.slope @ parts["silent"])'),
            "is zero",
        ),
        (lambda *_: None, "Return a dictionary"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w23b.check(mistake)


def test_toy_slopes_are_derivatives_at_the_unpatched_prompts():
    objects = ("coin", "rope")
    run = w23b.toy_run(objects, 9, torch.Generator().manual_seed(0))
    items = gpt2.deal(5, seed=23)[0]
    prompts, donors = (
        [dataclasses.replace(item, thing=objects[item.slot ^ turn]) for item in items]
        for turn in (0, 1)
    )
    pairs = run(prompts, donors)
    state = pairs.state.requires_grad_()
    margin = pairs.patched(state)
    assert_close(margin, pairs.margin)
    (slope,) = torch.autograd.grad(margin.sum(), state)
    assert_close(slope, pairs.slope)
    assert_close(pairs.donor_margin, run(donors, prompts).margin)
    assert not torch.allclose(pairs.donor_margin, pairs.patched(pairs.donor_state))


@pytest.mark.parametrize("gap", [0.01, 0.00001])
def test_a_readable_object_can_give_a_tiny_patch(gap):
    """The layer writes (a, b), the margin reads a, and the objects differ mainly in b."""
    a, b, c = torch.eye(3)
    matrix = torch.stack((a, b), dim=1)
    change = b + gap * c
    assert_close(change @ matrix, torch.tensor([0.0, 1.0]))
    parts = gpt2.mixed_direction(change, -a, matrix)
    assert_close(parts["silent"], c)
    moved = gpt2.patch_along(torch.zeros(1, 3), change[None], parts["mixed"])
    assert_close(moved[0] @ a, torch.tensor(-gap / 2), atol=1e-9, rtol=1e-5)


# The experiment


@torch.no_grad()
def test_patches_and_slopes_match_the_stock_model(model):
    """Change the activations inside an ordinary forward pass, and compare the margins."""
    items = [*gpt2.deal(4, seed=5)[0]]
    donors = [gpt2.repeat_other_name(item) for item in items]
    pairs = w23b.decoder_run(model.name)(items, donors)
    layer = w23b.LAYER[model.name]
    mlp = model.blocks[layer].mlp
    writer = mlp.c_proj if model.name == "GPT-2" else mlp.down_proj
    tokens = model.encode([item.text(gpt2.PAPER) for item in items])
    right, wrong = (
        torch.tensor([model.token(f" {getattr(item, name)}") for item in items])
        for name in ("answer", "repeated")
    )

    def stock(state=None):
        seen = []

        def edit(_, given):
            new = given[0].clone()
            seen.append(new[:, -1].clone())
            if state is not None:
                new[:, -1] = state
            return (new,)

        handle = writer.register_forward_pre_hook(edit)
        try:
            logits = model.model(tokens, use_cache=False).logits[:, -1]
        finally:
            handle.remove()
        rows = torch.arange(len(items))
        return logits[rows, right] - logits[rows, wrong], seen[0]

    margin, state = stock()
    assert_close(pairs.margin, margin, atol=2e-3, rtol=1e-4)
    assert_close(pairs.state, state, atol=2e-3, rtol=1e-3)
    assert_close(
        pairs.patched(pairs.donor_state), stock(pairs.donor_state)[0], atol=2e-3, rtol=1e-3
    )
    step = 0.02 * pairs.state.norm(dim=1, keepdim=True) * pairs.slope
    step /= pairs.slope.norm(dim=1, keepdim=True)
    moved = pairs.patched(pairs.state + step) - pairs.patched(pairs.state - step)
    assert_close(moved, 2 * (step * pairs.slope).sum(1), atol=2e-2, rtol=5e-2)


def test_the_random_half_is_silent():
    generator = torch.Generator().manual_seed(1)
    matrix = torch.randn(12, 4, generator=generator)
    parts = w23b.random_silent(torch.zeros(12), matrix @ torch.ones(4), matrix)
    assert_close(parts["silent"] @ matrix, torch.zeros(4), atol=1e-5, rtol=0)
    assert_close(parts["silent"].norm(), torch.tensor(1.0))


def test_swapped_in_the_test_only():
    """The direction keeps its prompts. The tested prompts and donors trade objects."""
    building, testing = gpt2.deal(4, 4, seed=1)
    seen: list[Any] = []
    run = w23b.swapped_in_the_test(lambda *pairs: seen.append(pairs), testing)  # type: ignore
    for items in (building, testing):
        donors = [dataclasses.replace(item, thing=f"not {item.thing}") for item in items]
        run(items, donors)
        prompts, given = seen.pop()
        assert (prompts, given) == ((items, donors) if items is building else (donors, items))


def test_the_range_control_stops_a_push_at_the_boundary():
    """Two units, and only the second one counts. The donors differ far beyond the natural range."""
    names = [gpt2.Item(pair, 0, "barn", "book") for pair in (("A", "B"), ("C", "D"))]

    def run(prompts, donors):
        size = 1.0 if prompts[0] is names[0] else 50.0
        state = torch.tensor([[0.0, 0.0]])
        donor_state = torch.tensor([[size, -1.0]])
        matrix, slope = torch.tensor([[0.0], [1.0]]), torch.tensor([[0.0, -1.0]])
        side, margin = torch.ones(1), torch.zeros(1)
        return w23b.Pairs(
            side, margin, margin, state, donor_state, slope, matrix, lambda new: new @ slope[0]
        )

    limited, recipe = w23_models.kept_in_range(run)
    built = limited(names[:1], names[:1])
    parts = recipe(built.difference, torch.tensor([0.0, 1.0]), built.output_matrix)
    tested = limited(names[1:], names[1:])
    change = tested.donor_state - tested.state
    pushed = tested.state + (change @ parts["mixed"])[:, None] * parts["mixed"]
    natural = torch.cat([built.state, built.donor_state]) @ parts["active"]
    assert pushed @ parts["active"] > natural.max() + 1  # out of range
    assert_close(tested.patched(pushed), -natural.max()[None])
    free = run(names[1:], names[1:]).patched(pushed)
    assert free < tested.patched(pushed) - 1


def swap(prompts_get, donors_get):
    """The right answer with another way of handing out the two objects."""
    return changed("objects[item.slot]", prompts_get, "objects[1 - item.slot]", donors_get)


@pytest.mark.parametrize(
    "choice",
    [
        broken(),
        swap("objects[0]", "objects[1]"),  # the object doesn't follow the slot
        swap("random.choice(objects)", "random.choice(objects)"),
        swap("objects[item.slot]", "objects[item.slot]"),  # the donor is the prompt
        changed("tested = pairs(testing)", "tested = pairs(building)"),
        changed("built.output_matrix", "built.output_matrix[:, :9]"),
    ],
)
def test_every_choice_can_be_shown(choice):
    """The notebook runs the experiment before the check, so that you see what your choice does."""
    try:
        result = w23b.experiment(choice, models=("GPT-2",), count=8)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    result = w23b.core.readable(result)
    assert "book or ring" in w23b.summary(result)
    plt.close(w23b.draw(result))


# Saved results


def signed(value):
    return w23b.w21b.signed(value).replace("-", "−")


@pytest.fixture(scope="module")
def saved():
    return w23b.core.saved("W23b")


def test_the_slot_row_repeats_the_first_exercise(saved):
    first = w23b.core.saved("W23")["paper"]
    slot = saved["GPT-2"]["slot"]
    assert slot["mixed patch"]["mean"] == pytest.approx(first["edits"]["mixed"]["shift"], abs=0.002)
    assert slot["right to wrong"] == first["edits"]["mixed"]["answers flipped"]


def guide():
    text = (w23b.core.HERE / "README.md").read_text(encoding="utf-8")
    week = text.split("\n## W23 ·")[1].split("\n## W24 ·")[0]
    return week.split("\n### Second exercise")[1]


def test_guide_quotes_the_saved_result(saved):
    rows, text = saved["GPT-2"], guide()
    book, swapped = rows["book or ring"], rows["book or ring, swapped in the test"]
    low, high = map(signed, book["whole prompt"]["interval"])
    slot, random_half = rows["slot"], rows["slot, random silent half"]
    quotes = [
        f"by {signed(book['whole prompt']['mean'])} logits on average (95% interval {low} to {high})",
        f"the mean absolute shift is only {book['whole prompt, size']:.2f}",
        f"by {signed(book['mixed patch']['mean'])}, twice as far as for the slot",
        f"*raises* the margin by {swapped['mixed patch']['mean']:.2f}",
        f"{book['right to wrong']} of 96 right answers",
        (
            f"{signed(slot['forecast']['mean'])} for the slot and "
            f"{signed(book['forecast']['mean'])} for *book* or *ring*"
        ),
        f"the patch gives {signed(random_half['mixed patch']['mean'])}",
        f"transfer from that half is just {signed(random_half['forecast']['mean'])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert book["right before"] == 96
    assert book["whole prompt, right to wrong"] == 0
    small = saved["SmolLM2"]["book or ring"]
    assert (
        f"In SmolLM2 the mixed patch moves the margin by {signed(small['mixed patch']['mean'])}"
        in text
    )
    assert f"only {small['right to wrong']} of {small['right before']} answers flips" in text
    for model in saved.values():
        book, slot = model["book or ring"], model["slot"]
        assert book["mixed patch"]["mean"] < 1.5 * slot["mixed patch"]["mean"] < 0
        assert abs(book["whole prompt"]["mean"]) < 0.1 * abs(book["mixed patch"]["mean"])


def test_guide_quotes_the_longer_run():
    models, text = w23b.core.saved("W23_models"), guide()
    guide_text = (w23b.core.HERE / "README.md").read_text(encoding="utf-8")
    first = guide_text.split("\n## W23 ·")[1].split("\n### Second exercise")[0]
    original = w23b.core.saved("W23")["paper"]
    printed = w23_models.summary(models)
    assert f"Additional diagnostics on all {original['prompts']} test prompts" in printed
    active = original["active coordinate"]
    assert f"{original['prompts']} unpatched test prompts and their donors" in first
    assert f"{active['moved by mixed patch (natural SDs)']:.1f} standard deviations" in first
    assert active["outside natural range (%)"] == 100

    # Clipping uses a different direction, fitted and tested on smaller sets.
    run = models["GPT-2"]
    count = run["prompts"]
    assert (
        f"first {count} building prompts and tested it on the first {count} test prompts" in first
    )
    assert f"building on {count} prompts and testing on {count}" in text
    for title, free, section in (
        ("slot", run["slot"], first),
        ("book or ring", run["pairs of objects"]["book or ring"], text),
    ):
        clipped = run["kept in range"][title]
        assert (
            f"from {signed(free['mixed patch']['mean'])} to {signed(clipped['mean'])} logits "
            f"and flips fell from {free['right to wrong']} to {clipped['right to wrong']}"
        ) in section
    for model in models.values():
        assert all(row["right to wrong"] == 0 for row in model["kept in range"].values())
        pairs = model["pairs of objects"].values()
        assert len(pairs) == 15
        assert max(pair["mixed patch"]["mean"] for pair in pairs) < -1
        assert all(
            abs(pair["mixed patch"]["mean"]) > 4 * abs(pair["whole prompt"]["mean"])
            for pair in pairs
        )
    alone = run["only in the layer"]["book or ring"]
    held, running = (alone[way]["size"] for way in ("held", "running"))
    assert (
        f"MLP 8 alone on all {original['prompts']} test prompts. The mean absolute shift is "
        f"{held:.2f} logits with later layers held and {running:.2f} with them running."
    ) in guide_text
    apart = run["how far apart"]
    book, slot = (apart[title]["apart"] for title in ("book or ring", "slot"))
    rows = [apart[" or ".join(pair)] for pair in w23_models.PLACES]
    places = [row["apart"] for row in rows]
    shifts = [row["mixed patch"]["mean"] for row in rows]
    assert len(places) == len(shifts) == 3
    assert (
        f"gap along the silent direction is {book:.1f} for the object and {slot:.1f} for the slot. "
        f"For three pairs of places it's {min(places):.1f} to {max(places):.1f}, "
        "and the patch moves the margin by "
        f"{signed(max(shifts))} to {signed(min(shifts))}."
    ) in text
