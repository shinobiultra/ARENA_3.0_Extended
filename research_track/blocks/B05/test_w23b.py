"""Check W23's second exercise against wrong answers, the stock models and its saved results."""

import inspect
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w23b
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
    namespace = dict(vars(w23b))
    exec(source, namespace)  # noqa: S102
    return namespace["test_recipe"]


THE_OTHER_WAY = changed("return run(prompts, donors)", "return run(donors, prompts)")


@pytest.mark.parametrize("answer", [w23b.test_recipe, one_by_one, THE_OTHER_WAY])
def test_check_accepts_correct_answers(answer):
    w23b.check(answer)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Not yet, the difference"),
        (changed("objects[item.slot]", "objects[0]"), "the two objects"),
        (changed("[item.slot]", "[0]", "[1 - item.slot]", "[1]"), "no chance with these pairs"),
        (changed("= pairs(building), ", "= pairs(testing), "), "all building items"),
        (
            changed("(built.difference, built.gradient", "(tested.difference, tested.gradient"),
            "testing items",
        ),
        (changed("built.gradient, ", "-built.gradient, "), "points up"),
        (
            changed("tested.donor_margin - ", "tested.patched(tested.donor_state) - "),
            "just this layer",
        ),
        (changed("tested.state + patch", "tested.donor_state"), "all of the donor's activations"),
        (changed("tested.state + patch) - tested.margin", "tested.state + patch)"), "is a shift"),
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
    book, key = rows["book or ring"], rows["key or map"]
    low, high = map(signed, book["whole prompt"]["interval"])
    slot, random_half = rows["slot"], rows["slot, random silent half"]
    quotes = [
        f"by {signed(book['whole prompt']['mean'])} logits (95% interval {low} to {high})",
        f"by {signed(book['mixed patch']['mean'])}",
        f"{book['right to wrong']} of 96 right answers",
        f"it's {signed(key['mixed patch']['mean'])} and {key['right to wrong']} of 96",
        (
            f"{signed(slot['forecast']['mean'])} for the slot and "
            f"{signed(book['forecast']['mean'])} for *book* or *ring*"
        ),
        f"the patch gives {signed(random_half['mixed patch']['mean'])}",
    ]
    for title, question, measure in (
        ("Slot, mixed patch", "slot", "mixed patch"),
        ("*Book* or *ring*, mixed patch", "book or ring", "mixed patch"),
        ("*Book* or *ring*, whole prompt", "book or ring", "whole prompt"),
    ):
        cells = [signed(saved[name][question][measure]["mean"]) for name in ("GPT-2", "SmolLM2")]
        quotes.append(f"| {title} | {' | '.join(cells)} |")
    assert not [quote for quote in quotes if quote not in text]
    assert book["right before"] == key["right before"] == 96
