"""Compare W52 with stock GPT-2, wrong answers and its saved result."""

from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import itertools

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
    core.clear_hooks()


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


def uses_up_the_list(model, tokens, donor, cells):
    mine = []
    while cells:
        mine.append(cells.pop())
    return w52.patch_together(model, tokens, donor, mine)


@pytest.mark.parametrize("answer", [w52.patch_together, one_hook_per_cell, uses_up_the_list])
def test_check_accepts_correct_answers(answer, capsys):
    w52.check(answer)
    assert "passes all checks" in capsys.readouterr().out


def test_your_function_cannot_change_our_lists():
    top = w52.ranked()[: w52.TOP]
    kept = list(top)
    assert w52.swap(uses_up_the_list, top) == w52.swap(w52.patch_together, kept) and top == kept


def crashes(model, tokens, donor, cells):
    def swap(module, args):
        return (args[0].unflatten(-1, (12, 64))[:, 99],)

    model.transformer.h[3].attn.c_proj.register_forward_pre_hook(swap)
    return model(tokens).logits[:, -1]


def test_a_crash_does_not_spoil_the_next_try():
    with pytest.raises(IndexError):
        w52.check(crashes)
    w52.check(w52.patch_together)


@pytest.mark.parametrize(
    "cell", [w52.experiment, w52.by_word, w52.at_to, w52.check], ids=lambda cell: cell.__name__
)
def test_gpt2_is_clean_after_you_stop_a_cell(cell):
    def stopped(model, tokens, donor, cells):
        """You press stop in your second run, and the hooks of the first are still there."""
        broken()(model, tokens, donor, [(5, 4, 1)])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cell(stopped)
    assert not core.clear_hooks()


def test_our_own_function_can_be_stopped_too(monkeypatch):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    data = w52.sentences()
    monkeypatch.setattr(core.load()[1].transformer.h[7], "forward", stop)
    with pytest.raises(KeyboardInterrupt):
        w52.patch_together(core.load()[1], data.tokens, data.donor, [(5, 4, 1), (8, 5, 2)])
    assert not core.clear_hooks()


def late_binding(model, tokens, donor, cells):
    hooks = []
    for layer, head, position in cells:

        def swap(module, args):
            outputs = args[0].unflatten(-1, (12, 64)).clone()
            # The mistake: every hook uses the last cell of the loop.
            outputs[:, position, head] = donor[layer][:, position, head]  # noqa: B023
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


def last_group_of_a_layer(model, tokens, donor, cells):
    """It would be right if all cells of a layer stood next to each other."""
    groups = itertools.groupby(cells, key=lambda cell: cell[0])
    by_layer = {layer: list(some) for layer, some in groups}
    kept = [cell for some in by_layer.values() for cell in some]
    return w52.patch_together(model, tokens, donor, kept)


def one_place_per_head(model, tokens, donor, cells):
    """Keeps the last position of every head, and forgets the others."""
    place = {(layer, head): position for layer, head, position in cells}
    return w52.patch_together(model, tokens, donor, [(*key, at) for key, at in place.items()])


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
        (one_place_per_layer, "Swap exactly the cells"),
        (last_group_of_a_layer, "Swap exactly the cells"),
        (one_place_per_head, "Swap exactly the cells"),
        (lambda m, t, d, c: one_place_per_head(m, t, d, c[::-1]), "Swap exactly the cells"),
        (lambda m, t, d, c: w52.patch_together(m, t, d, c[:1]), "Only the first cell"),
        (lambda m, t, d, c: w52.patch_together(m, t, d, c[-1:]), "Only the last cell"),
        (lambda m, t, d, c: m(t).logits, "last word's scores"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with torch.no_grad(), pytest.raises(AssertionError, match=message):
        w52.check(mistake)


def running_total(cells, fall):
    added, together, total = [], [], 0
    for count, cell in enumerate(cells, start=1):
        total += fall([cell])
        added.append(total)
        together.append(fall(list(cells[:count])))
    return added, together


def scales_the_sum(cells, fall):
    """Never swaps two cells in one run."""
    added, _ = running_total(cells, fall)
    return added, [count * total for count, total in enumerate(added, start=1)]


def pops_from_the_list(cells, fall):
    added, swapped, together = [], [], []
    while cells:
        swapped.append(cells.pop(0))
        added.append(sum(added[-1:]) + fall([swapped[-1]]))
        together.append(fall(swapped))
    return torch.tensor([added, together], dtype=torch.float64)


@pytest.mark.parametrize("answer", [w52.climb, running_total, pops_from_the_list])
def test_check_accepts_a_correct_climb(answer, monkeypatch):
    w52.check_climb(answer)
    worth = lambda _, cells: {"together": sum(0.1 * head + layer for layer, head, _ in cells)}
    monkeypatch.setattr(w52, "swap", worth)
    result, ours = w52.at_to(climb=answer), w52.at_to()
    for name in ("added", "together"):
        assert result[name] == pytest.approx(ours[name])
        assert all(type(value) is float for value in result[name])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda cells, fall: w52.climb(cells, fall)[::-1], "changed places"),
        (lambda cells, fall: ([fall([c]) for c in cells], w52.climb(cells, fall)[1]), "as you go"),
        (lambda cells, fall: ([fall(c) for c in cells], []), r"`\[cell\]`"),
        (lambda cells, fall: (w52.climb(cells, fall)[0],) * 2, "in one run"),
        (scales_the_sum, "in one run"),
        (lambda cells, fall: w52.climb(cells[:3], fall), "one number per step"),
        (lambda cells, fall: ([0] * 5, w52.climb(cells, fall)[1]), "one at a time"),
        (lambda cells, fall: w52.climb(sorted(cells), fall), "in the order"),
    ],
)
def test_check_names_a_wrong_climb(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w52.check_climb(mistake)


# The experiments


@torch.no_grad()
def test_the_map_agrees_with_single_swaps():
    data, effects = w52.sentences(), w52.effects()
    assert effects.shape == (12, 12, 5)
    for layer, head, position in [(7, 4, 5), (4, 3, 3), (6, 0, 5), (2, 5, 4)]:
        cell = [(layer, head, position)]
        margin = data.score(w52.patch_together(data.model, data.tokens, data.donor, cell))
        change = (data.margin - margin).mean()
        assert_close(change, effects[layer, head, position - 1], atol=2e-3, rtol=0)


@torch.no_grad()
def test_swapping_every_cell_gives_the_twins_answer():
    """The final token agrees and every layer imports the twin’s head writes there."""
    data = w52.sentences()
    margin = data.score(w52.patch_together(data.model, data.tokens, data.donor, w52.CELLS))
    assert_close(margin, data.other)
    assert (margin < 0).all() and (data.margin > 0).all()
    assert all(a.split()[2:] == b.split()[2:] for a, b in zip(data.texts, data.twins, strict=True))
    assert all((a.split()[1] + "s") == b.split()[1] or a.split()[1] == b.split()[1] + "s"
               for a, b in zip(data.texts, data.twins, strict=True))  # fmt: skip


def test_held_comparisons_reuse_the_same_two_swaps():
    full_swaps = []

    def counted(model, tokens, donor, cells):
        if len(cells) == len(w52.CELLS):
            full_swaps.append(len(tokens))
        return w52.patch_together(model, tokens, donor, cells)

    result = w52.experiment(counted)
    saved = core.saved("W52")["map"]
    # One swap with each group held. The twin run already supplies the full reference.
    assert full_swaps == [64, 64]
    gaps = "all minus the two groups, per sentence"
    assert result[gaps] == pytest.approx(saved[gaps], abs=0.01)
    assert result["the five, 715 held"]["together"] == pytest.approx(
        saved["the five, 715 held"]["together"], abs=0.01
    )


def test_forgotten_hooks_spoil_the_row_that_must_be_zero():
    five, rest, zero, *_ = w52.experiment(broken())["rows"].values()
    assert five["together"] == pytest.approx(6.3, abs=0.05)
    assert rest["together"] == pytest.approx(7.1, abs=0.05)
    assert zero["together"] == pytest.approx(7.1, abs=0.05)
    assert not core.clear_hooks()


# The saved result and the guide


def test_the_guide_quotes_the_first_two_runs():
    result = core.saved("W52")["map"]
    for row in result["top"]:
        assert f"| {row['head']} | *cabinet* | {row['map']:.2f} |" in GUIDE
        assert row["word"] == "cabinet"
    assert result["map runs"] == 46_080 and result["sentences"] == 64
    five, rest, zero, away, held = result["rows"].values()
    for row, map_says, together in ((five, 5.4, 6.3), (rest, 1.8, 4.2), (held, 1.8, 0.8)):
        assert round(row["map"], 1) == map_says and round(row["together"], 1) == together
        low, high = row["interval"]
        assert f"{together}" in GUIDE and f"[{low:.1f}, {high:.1f}]" in GUIDE
    assert round(five["together"] - five["map"], 1) == 0.9
    assert round(rest["together"] - rest["map"], 1) == 2.4
    assert five["wrong verb"] == 1 and round(100 * rest["wrong verb"]) == 70
    assert zero["map"] == zero["together"] == 0
    assert away["cells"] == 139 * 5
    assert held["wrong verb"] == 0 and "no verb flips" in GUIDE
    alone = result["the five, 715 held"]
    assert f"swapped only the five. It's {alone['together']:.1f} again." in GUIDE
    # A match to one decimal place need not hold sentence by sentence or at full precision.
    subtotal = alone["together"] + held["together"]
    assert round(subtotal, 1) == round(result["total"], 1)
    assert f"{alone['together']:.3f} and {held['together']:.3f} logits on average" in GUIDE
    assert f"against {result['total']:.3f} for swapping everything" in GUIDE
    assert f"gap is about {result['total'] - subtotal:.3f} before rounding" in GUIDE
    low, high = result["all minus the two groups, per sentence"]
    assert 0.8 < min(-low, high) and max(-low, high) < 1.2 and "off by about a logit" in GUIDE
    assert f"All heads together cost {result['total']:.1f}, but the first two rows" in GUIDE
    assert "add up to 7.1 at the precision shown" in GUIDE
    assert f"one at a time they come to {five['map']:.1f}, together to 6.3" in GUIDE
    assert round(five["together"] + rest["together"], 1) == 10.5 and "add up to 10.5" in GUIDE
    share = (
        f"{away['together']:.1f}, with the wrong verb in {64 * away['wrong verb']:.0f} of the 64"
    )
    assert share in GUIDE
    assert round(result["total"], 1) == 7.1
    assert max(map(abs, result["five other heads"])) < 0.1
    assert len(result["five other heads"]) == 8
    sizes = (result["kept, MB"], result["kept for the last word only, MB"])
    assert [round(size) for size in sizes] == [14, 2]


def test_the_guide_quotes_the_five_words():
    rows = core.saved("W52")["words"]
    assert max(w52.WORDS, key=lambda w: rows[w]["together"] - rows[w]["map"]) == "to"
    link = rows["to"]
    low, high = link["interval"]
    assert (round(link["map"], 1), round(link["together"], 1)) == (0.7, 3.2)
    assert f"add up to 0.7. Together they cost 3.2 [{low:.1f}, {high:.1f}]" in GUIDE
    for name, together in (("to, the five held", 0.4), ("to, 7.4 and 8.5 held", 0.7)):
        assert (round(rows[name]["map"], 1), round(rows[name]["together"], 1)) == (0.7, together)
    assert "shrinks to 0.4, and holding only 7.4 and 8.5 is nearly enough (0.7)" in GUIDE


def test_the_guide_quotes_the_climb():
    result = core.saved("W52")["climb"]
    added, together = result["added"], result["together"]
    half = result["all"]["together"] / 2
    assert [value > half for value in together[:3]] == [False, False, True]
    assert f"The map gave them {added[2]:.1f}, and together they cost {together[2]:.1f}" in GUIDE
    assert max(added) < 0.8 and f"{max(together):.1f}" == "3.1"
    three = [[round(value, 1) for value in row[:3]] for row in (together, added)]
    assert three == [[0.2, 0.9, 1.8], [0.2, 0.4, 0.5]]
    assert "goes from 0.2 to 0.9 and 1.8, while the map says 0.2, 0.4 and 0.5" in GUIDE
    assert [value > 2 for value in together[:5]] == [False] * 4 + [True]
    steps = [new - old for old, new in itertools.pairwise(together)]
    assert max(steps[2:]) < 0.6 and min(steps) < 0 and "a few even give something back" in GUIDE


def test_the_vote_tips_in_the_middle():
    """The guide's last snippet: turn the heads at "to" a part of the way to the twin's."""
    data, falls = w52.sentences(), []
    cells = [(layer, head, w52.TO) for layer in range(12) for head in range(12)]
    for share in (0.25, 0.5, 0.75, 1.0):
        between = [own.lerp(twin, share) for own, twin in zip(data.outputs, data.donor)]
        falls.append(round(w52.swap(w52.patch_together, cells, between)["together"], 1))
    assert falls == [0.2, 1.3, 2.7, 3.2] and "0.2, 1.3, 2.7 and 3.2." in GUIDE
    assert [round(falls[-1] * share, 1) for share in (0.25, 0.5, 0.75)] == [0.8, 1.6, 2.4]
    assert "the lead would fall by 0.8, 1.6, 2.4 and 3.2" in GUIDE


def test_the_figure_draws():
    w52.draw(core.saved("W52")["climb"])
