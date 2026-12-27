"""Compare W52 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import common as core
from . import w52

README = (core.HERE / "README.md").read_text(encoding="utf-8")
GUIDE = README[README.index("## W52") : README.index("## W53")]


@pytest.fixture(scope="module", autouse=True)
def gpt2():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


@pytest.fixture(autouse=True)
def no_hooks_stay(gpt2):
    yield
    for block in gpt2.transformer.h:
        block.attn.c_proj._forward_pre_hooks.clear()


def broken():
    namespace = {}
    exec(dedent(w52.BROKEN), namespace)  # noqa: S102
    return namespace["leaves_hooks"]


# The exercise


def one_hook_per_cell(model, tokens, donor, cells):
    hooks = []
    for layer, head, position in cells:

        def swap(module, args, layer=layer, head=head, position=position):
            outputs = args[0].clone()
            columns = slice(64 * head, 64 * head + 64)
            outputs[:, position, columns] = donor[layer][:, position, head]
            return outputs

        hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(swap))
    scores = model(tokens).logits[:, -1]
    for hook in hooks:
        hook.remove()
    return scores


@pytest.mark.parametrize("answer", [w52.patch_together, one_hook_per_cell])
def test_check_accepts_correct_answers(answer):
    w52.check(answer)


def late_binding(model, tokens, donor, cells):
    hooks = []
    for layer, head, position in cells:

        def swap(module, args):
            outputs = args[0].unflatten(-1, (12, 64)).clone()
            outputs[:, position, head] = donor[layer][:, position, head]
            return (outputs.flatten(-2),)

        hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(swap))
    scores = model(tokens).logits[:, -1]
    for hook in hooks:
        hook.remove()
    return scores


def adds_single_swaps(model, tokens, donor, cells):
    plain = model(tokens).logits[:, -1]
    singles = [w52.patch_together(model, tokens, donor, [cell]) for cell in cells]
    return plain + sum(single - plain for single in singles)


def holds_the_others(model, tokens, donor, cells):
    held = [outputs[: len(tokens)].clone() for outputs in w52.sentences().outputs]
    for layer, head, position in cells:
        held[layer][:, position, head] = donor[layer][:, position, head]
    return w52.patch_together(model, tokens, held, w52.CELLS)


def forgets_to_return(model, tokens, donor, cells):
    hook = model.transformer.h[cells[0][0]].attn.c_proj.register_forward_pre_hook(
        lambda module, args: None
    )
    scores = model(tokens).logits[:, -1]
    hook.remove()
    return scores


def one_place_per_layer(model, tokens, donor, cells):
    """Groups the cells by layer, and then uses the first position for all heads of a layer."""
    first = {}
    for layer, _, position in cells:
        first.setdefault(layer, position)
    return w52.patch_together(model, tokens, donor, [(at, h, first[at]) for at, h, _ in cells])


def changes_the_donor(model, tokens, donor, cells):
    scores = w52.patch_together(model, tokens, donor, cells)
    donor[0] += 1
    return scores


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Remove your hooks"),
        (late_binding, "Swap"),
        (adds_single_swaps, "adds up single swaps"),
        (holds_the_others, "Don't hold them"),
        (forgets_to_return, "Nothing changed"),
        (changes_the_donor, "changed `donor`"),
        (lambda m, t, d, c: w52.patch_together(m, t, d, c[:1]), "Only the first cell"),
        (lambda m, t, d, c: w52.patch_together(m, t, d, c[-1:]), "Only the last cell"),
        (lambda m, t, d, c: m(t).logits, "last word's scores"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with torch.no_grad(), pytest.raises(AssertionError, match=message):
        w52.check(mistake)


# The experiment


@torch.no_grad()
def test_the_map_agrees_with_single_swaps():
    data, effects = w52.sentences(), torch.tensor(core.saved("W52_map")["effects"])
    assert effects.shape == (12, 12, 5)
    for layer, head, position in [(7, 4, 5), (4, 3, 3), (6, 0, 5), (2, 5, 4)]:
        cell = [(layer, head, position)]
        margin = data.score(w52.patch_together(data.model, data.tokens, data.donor, cell))
        change = (data.margin - margin).mean()
        assert_close(change, effects[layer, head, position - 1], atol=2e-3, rtol=0)


@torch.no_grad()
def test_swapping_every_cell_gives_the_twins_answer():
    """The words themselves still differ, so this isn't exactly the twin's run."""
    data = w52.sentences()
    margin = data.score(w52.patch_together(data.model, data.tokens, data.donor, w52.CELLS))
    assert (margin < 0).all() and (data.margin > 0).all()
    assert all(a.split()[2:] == b.split()[2:] for a, b in zip(data.texts, data.twins, strict=True))
    assert all((a.split()[1] + "s") == b.split()[1] or a.split()[1] == b.split()[1] + "s"
               for a, b in zip(data.texts, data.twins, strict=True))  # fmt: skip


def test_forgotten_hooks_spoil_the_control():
    result = w52.experiment(broken())
    assert result["two runs"]["the five"]["together"] == pytest.approx(6.3, abs=0.05)
    assert result["two runs"]["everything else"]["together"] == pytest.approx(7.1, abs=0.05)
    assert min(result["five other heads"]) > 7
    assert not any(b.attn.c_proj._forward_pre_hooks for b in core.load()[1].transformer.h)


# The saved result and the guide


def test_the_guide_quotes_the_saved_result():
    result = core.saved("W52")
    for row in result["top"]:
        assert f"| {row['head']} | *cabinet* | {row['map']:.1f} |" in GUIDE
        assert row["word"] == "place"
    assert result["map runs"] == 46_080 and result["sentences"] == 64
    five, rest = result["two runs"].values()
    link = result["at each word"]["link"]
    for row, map_says, together in ((five, 5.4, 6.3), (rest, 1.8, 4.2), (link, 0.7, 3.2)):
        assert round(row["map"], 1) == map_says and round(row["together"], 1) == together
        assert f"add up to {map_says}" in GUIDE or f"added up to {map_says}" in GUIDE
    for row in (five, rest):
        low, high = row["interval"]
        assert f"[{low:.1f}, {high:.1f}]" in GUIDE
    assert five["wrong verb"] == 1 and round(100 * rest["wrong verb"]) == 70
    assert round(result["total"], 1) == 7.1
    assert round(result["at the link, the five held"], 1) == 0.4
    assert max(map(abs, result["five other heads"])) < 0.1
    assert len(result["five other heads"]) == 8
    sizes = (result["kept, MB"], result["kept for the last word only, MB"])
    assert [round(size) for size in sizes] == [14, 2]
    few, others = result["the five largest at the link"], result["the others at the link"]
    assert result["at the link"] == re.findall(r"\d+\.\d+", GUIDE[GUIDE.index("Five are enough") :])[:5]
    assert (round(few["map"], 1), round(few["together"], 1)) == (0.6, 2.5)
    assert (others["cells"], round(others["together"], 1)) == (139, 0.2)


def test_the_figure_draws():
    w52.draw(core.saved("W52"))
