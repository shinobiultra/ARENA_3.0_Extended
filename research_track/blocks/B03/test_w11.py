"""Compare W11 with stock GPT-2, wrong answers and its saved result."""

import inspect
import math
import re
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import texts, w11

README = (core.HERE / "README.md").read_text(encoding="utf-8")
MINUS = "\N{MINUS SIGN}"


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


@pytest.fixture(scope="module")
def tokens(model):
    return texts.passages().measured[:3, :12]


def broken():
    namespace = {"torch": torch}
    exec(dedent(w11.BROKEN), namespace)  # noqa: S102
    return namespace["broken_matched_edits"]


# The exercise


def word_by_word(states, axis, direction):
    erased, pushed = states.clone(), states.clone()
    unit = direction / direction.square().sum().sqrt()
    for text in range(states.shape[0]):
        for word in range(states.shape[1]):
            erased[text, word, axis] = 0
            pushed[text, word] += abs(float(states[text, word, axis])) * unit
    return [erased, pushed]


def in_double_precision(states, axis, direction):
    keep = torch.arange(states.shape[-1]) != axis
    states = states.double()
    unit = torch.nn.functional.normalize(direction.double(), dim=0)
    return states * keep, states + torch.einsum("tw,d->twd", states[..., axis].abs(), unit)


@pytest.mark.parametrize("answer", [w11.matched_edits, word_by_word, in_double_precision])
def test_check_accepts_correct_answers(answer):
    w11.check(answer)


def edits_in_place(states, axis, direction):
    pushed = w11.matched_edits(states, axis, direction)[1]
    states[..., axis] = 0
    return states, pushed


def without_the_axis(states, axis, direction):
    """Reads "along `direction`" as "leave coordinate `axis` alone"."""
    other = direction.clone()
    other[axis] = 0
    return w11.matched_edits(states, axis, other)


def push(distance_and_start):
    """A wrong answer that erases correctly and gets the push wrong."""

    def answer(states, axis, direction):
        erased = states.clone()
        erased[..., axis] = 0
        distance = states[..., axis : axis + 1].abs()
        return erased, distance_and_start(states, erased, distance, direction)

    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "along `direction`"),
        (push(lambda s, e, d, way: s + d * way), "Divide"),
        (push(lambda s, e, d, way: s + d.mean() * way / way.norm()), "own distance"),
        (push(lambda s, e, d, way: e + d * way / way.norm()), "original states"),
        (push(lambda s, e, d, way: s - e + s - s), "second copy"),
        (push(lambda s, e, d, way: s - d * way / way.norm()), "not against"),
        (lambda s, a, way: (w11.matched_edits(s, a, way)[1],) * 2, "first copy"),
        (lambda s, a, way: w11.matched_edits(s, a, way)[0], "Return two"),
        (edits_in_place, "changed `states`"),
        (without_the_axis, "also in coordinate `axis`"),
        (lambda s, a, way: w11.matched_edits(s, 1, way), "as it is given"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w11.check(mistake)


# The experiment


def test_our_states_match_stock_gpt2(model, tokens):
    states = w11.forward(tokens, core.LAYERS)
    stock = model(tokens, output_hidden_states=True)
    for ours, theirs in zip(states[:-1], stock.hidden_states[:-1], strict=True):
        assert_close(ours, theirs, atol=1e-2, rtol=1e-4)
    expected = stock.logits[:, 1:]
    assert_close(w11.finish(states[w11.AFTER], w11.AFTER), expected, atol=1e-2, rtol=1e-4)


def test_an_edit_does_what_a_hook_on_stock_gpt2_does(model, tokens):
    state = w11.forward(tokens)[w11.AFTER]
    panel = w11.Panel(state, state, w11.AFTER)
    erased, pushed = w11.matched_edits(panel.words, w11.BIG, w11.random_directions(1)[0])
    for words in (erased, pushed):

        def edit(block, args, kwargs, words=words):
            return (torch.cat([args[0][:, :1], words], dim=1), *args[1:]), kwargs

        block = model.transformer.h[w11.AFTER]
        hook = block.register_forward_pre_hook(edit, with_kwargs=True)
        try:
            expected = model(tokens).logits[:, 1:]
        finally:
            hook.remove()
        assert_close(panel.predict(words), expected, atol=1e-2, rtol=1e-4)


def test_an_edit_in_double_precision_reaches_the_model(model, tokens):
    state = w11.forward(tokens, w11.AFTER)[w11.AFTER]
    panel = w11.Panel(state, state, w11.AFTER)
    direction = w11.random_directions(1)[0]
    edits = w11.in_model_precision(in_double_precision)(panel.words, w11.BIG, direction)
    expected = w11.matched_edits(panel.words, w11.BIG, direction)
    for ours, theirs in zip(edits, expected, strict=True):
        assert_close(panel.damage(ours)[0], panel.damage(theirs)[0], atol=1e-2, rtol=1e-3)


def test_the_length_control_keeps_what_it_says(model, tokens):
    """Doubling 447 moves a state as far as erasing it. The other control keeps every length."""
    state = w11.forward(tokens, w11.AFTER)[w11.AFTER]
    seen = []

    class Recorder(w11.Panel):
        def measure(self, *edits, predict=None):
            seen.append(edits)
            return super().measure(*edits, predict=predict)

    panel = Recorder(state, state, w11.AFTER)
    w11.other_way(panel, w11.matched_edits, 2)
    (doubled,), rescaled = seen
    expected = panel.words.clone()
    expected[..., w11.BIG] *= 2
    assert_close(doubled, expected)
    for words in rescaled:
        assert_close(words.norm(dim=-1), panel.words.norm(dim=-1))
        assert (words - panel.words).norm(dim=-1).min() > 10


def test_changing_what_layernorm_divides_by(model, tokens):
    """With its own spreads nothing changes, and both changes together are the plain edit."""
    state = w11.forward(tokens, w11.AFTER)[w11.AFTER]
    panel = w11.Panel(state, state, w11.AFTER)
    norms = w11.LayerNorms(panel)
    erased, _ = w11.matched_edits(panel.words, w11.BIG, w11.random_directions(1)[0])
    for words in (panel.words, erased):
        spreads = norms.spreads(words)
        assert len(spreads) == 2 * (core.LAYERS - w11.AFTER) + 1
        found = norms.run(words, lambda place, centred, spread, own=spreads: centred / own[place])
        assert_close(found, panel.predict(words), atol=1e-2, rtol=1e-4)
    # The hooks are gone again.
    assert_close(panel.predict(panel.words), model(tokens).logits[:, 1:], atol=1e-2, rtol=1e-4)


def test_the_edit_at_the_first_token_does_what_a_hook_does(model, tokens):
    state = w11.forward(tokens, w11.AFTER)[w11.AFTER]
    found = w11.first_token(w11.Panel(state, state, w11.AFTER), w11.matched_edits, 1)
    logits = model(tokens).logits[:, 1:]

    def erase(block, args, kwargs):
        words = args[0].clone()
        words[:, 0, w11.BIG] = 0
        return (words, *args[1:]), kwargs

    hook = model.transformer.h[w11.AFTER].register_forward_pre_hook(erase, with_kwargs=True)
    try:
        damage = texts.Baseline(logits).damage(model(tokens).logits[:, 1:])
    finally:
        hook.remove()
    assert found["447 erased"] == pytest.approx(damage.mean().item(), rel=1e-2)


def test_no_edit_does_no_damage(model, tokens):
    state = w11.forward(tokens)[w11.AFTER]
    panel = w11.Panel(state, state, w11.AFTER)
    damage, kept = panel.damage(panel.words.clone())
    assert damage.abs().max() < 1e-2
    assert (kept == 1).all()


def test_the_damage_is_the_kl_divergence():
    before, after = torch.randn(2, 3, 4, 50, generator=torch.Generator().manual_seed(0))
    expected = torch.nn.functional.kl_div(
        after.log_softmax(-1), before.log_softmax(-1), reduction="none", log_target=True
    )
    assert_close(texts.Baseline(before).damage(after), 100 * expected.sum(-1).mean(1))


def test_the_two_edits_move_every_word_equally_far(model, tokens):
    words = w11.forward(tokens)[w11.AFTER][:, 1:]
    for direction in w11.random_directions(3):
        erased, pushed = (
            (edited - words).norm(dim=-1) for edited in w11.matched_edits(words, w11.BIG, direction)
        )
        assert_close(erased, pushed, atol=1e-3, rtol=1e-3)


def test_the_averages_come_from_other_texts(model):
    for source in (texts.passages(), texts.course_pages()):
        assert source.measured.shape == (texts.MEASURED, texts.LENGTH + 1)
        measured = {tuple(row) for row in source.measured.tolist()}
        assert not measured & {tuple(row) for row in source.aside.tolist()}


# The guide


def guide() -> str:
    """The W11 section, without the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W11"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W11")
    text, printed = guide(), w11.summary(result)
    own, pages = result["texts"].values()
    turned = result["rotation"]
    strength, one = result["reading strength"], result["one state"]
    alone, length = result["one change at a time"], result["length"]
    start = result["beginning of text"]
    weakest = list(strength["weakest"])
    sizes = result["largest coordinates"]
    others = result["pushes"]["other coordinates"].values()
    away = result["pushes"]["random directions"]
    depths = result["depths"].values()

    def damage(row, digits=1):
        return f"{row['damage']:.{digits}f}"

    def ranged(row):
        low, high = row["interval"]
        return f"{damage(row)} [{low:.1f}, {high:.1f}]"

    def changed(row):
        return w11.percent(1 - row["same best word"])

    quotes = [
        f"*{one['text']}*",
        f"{one['between -3 and 3']} of them lie between {MINUS}3 and 3",
        f"Coordinate 447 is {one['447']:.0f}",
        f"{w11.percent(one['share of 447'])} of this state's squared length",
        f"{w11.percent(sizes['447']['share'])} over all words together",
        f"0.7 [{own['447 erased']['interval'][0]:.1f}, {own['447 erased']['interval'][1]:.1f}]",
        ranged(own["random push"]),
        f"{changed(own['447 erased'])} of the words, against {changed(own['random push'])}",
        f"{len(away)} random directions and {len(others)} other coordinates",
        f"less than {int(min(*others, *away))}",
        f"{damage(pages['447 erased'])} against {damage(pages['random push'])}",
        f"Gain times the layer's weights is {strength['weakest']['447']:.2f} of the typical value",
        (
            f"{strength['weakest']['447']:.2f} times as far, "
            f"and it's {damage(strength['random push, shorter by that factor'])}"
        ),
        f"the other coordinates get larger, by {w11.percent(alone['the others grow by'])} on average",
        (
            f"losing 447 costs {damage(alone['447 lost'])} on its own, the rescaling "
            f"{damage(alone['others larger'])}, and both together {damage(own['447 erased'])}"
        ),
        f"{MINUS}{abs(sizes['64']['average']):.0f} at nearly every word",
        f"costs {damage(own['64 erased'])}",
        f"costs {damage(own['64 average'])}",
        f"In the figure it's {result['pushes']['eight largest']['64']:.0f}",
        f"doubling 447 costs {damage(length['447 doubled'])}",
        f"scaled back to the old length costs {damage(length['random push, old length'])}",
        (
            f"from {w11.percent(turned['largest share before'])} to "
            f"{100 * turned['largest share after']:.1f}%"
        ),
        f"where 447 is {start['447']:,.0f}",
        f"Erasing it there costs {start['447 erased']:.1f}",
        f"cost {min(start['random pushes']):.0f} to {max(start['random pushes']):.0f}",
        f"at most {math.ceil(10 * max(row['erased']['damage'] for row in depths)) / 10}",
        f"at least {int(min(row['random push']['damage'] for row in depths))}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert damage(own["447 erased"]) == "0.7"
    assert weakest[0] == "447"
    assert length["447 doubled"]["damage"] * 10 < length["random push, old length"]["damage"]
    together = own["447 erased"]["damage"]
    assert together < min(alone[name]["damage"] for name in ("447 lost", "others larger"))
    before_the_mistake = text.split("**Break it.**")[0]
    numbers = set(re.findall(r"\d+\.\d+(?!\])", before_the_mistake)) - {"1.2", "11.1"}
    assert not [number for number in numbers if number not in printed]


def test_the_mistake_does_what_the_guide_says(model):
    """We run only the part that the guide quotes: 447 and a few random directions."""
    source = texts.passages()
    states, aside = (
        w11.forward(rows, w11.AFTER)[w11.AFTER]
        for rows in (source.measured[:, : w11.WORDS + 1], source.aside)
    )
    panel = w11.Panel(states, aside, w11.AFTER)
    wrong = [broken()(panel.words, w11.BIG, one) for one in w11.random_directions(w11.FEW)]
    big, away = panel.measure(wrong[0][0]), panel.measure(*(pushed for _, pushed in wrong))
    text = guide().split("**Break it.**")[1]
    assert f"still costs {big['damage']:.1f}" in text
    assert f"a random direction costs {away['damage']:.1f} on average" in text
    assert f"by only {away['distance']:.1f}, against {big['distance']:.0f} for 447" in text
    assert away["damage"] < big["damage"]


def test_the_broken_run_fits_the_experiment():
    stand_in = SimpleNamespace(experiment=inspect.signature(w11.experiment).bind)
    call = eval(w11.BROKEN_RUN, {"w11": stand_in, "broken_matched_edits": broken()})
    assert call.arguments["matched_edits"].__name__ == "broken_matched_edits"


def test_the_figure_shows_every_dot_of_a_broken_run():
    result = core.saved("W11")
    pushed = result["pushes"]
    pushed["other coordinates"] = {name: 0.0 for name in pushed["other coordinates"]}
    pushed["random directions"] = [value / 200 for value in pushed["random directions"]]
    (axis,) = w11.draw(result).axes
    left, right = axis.get_xlim()
    dots = [float(np.asarray(line.get_xdata())[0]) for line in axis.lines]
    assert left < min(dots) and max(dots) < right
