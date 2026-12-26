"""Compare W12 with stock GPT-2, wrong answers and its saved result."""

import inspect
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
from . import texts, w12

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
    exec(dedent(w12.BROKEN), namespace)  # noqa: S102
    return namespace["broken_partners"]


# The exercise


def one_neuron_at_a_time(read, bound):
    found = []
    unit = [row / row.square().sum().sqrt() for row in read.double()]
    closest = []
    for i, one in enumerate(unit):
        scores = [float(one @ other) if j != i else -2.0 for j, other in enumerate(unit)]
        closest.append((max(scores), scores.index(max(scores))))
    for i, (score, j) in enumerate(closest):
        if closest[j][1] == i and i > j and score > bound:
            found.append((i, j))
    return found


def with_an_identity(read, bound):
    unit = torch.nn.functional.normalize(read, dim=1)
    cosine = torch.einsum("id,jd->ij", unit, unit) - 3 * torch.eye(len(read))
    best = cosine == cosine.amax(1, keepdim=True)
    return (best & best.T & (cosine > bound)).triu().nonzero()


@pytest.mark.parametrize("answer", [w12.partners, one_neuron_at_a_time, with_an_identity])
def test_check_accepts_correct_answers(answer):
    w12.check(answer)


def variant(normal=True, mutual=True, once=True, bounded=True, absolute=False, strict=True):
    """The solution with one step left out."""

    def answer(read, bound):
        unit = read / read.norm(dim=1, keepdim=True) if normal else read
        cosine = unit @ unit.T
        cosine = (cosine.abs() if absolute else cosine).fill_diagonal_(-100)
        closest, partner = cosine.max(dim=1)
        neuron = torch.arange(len(read))
        keep = torch.ones(len(read), dtype=torch.bool)
        if mutual:
            keep &= partner[partner] == neuron
        if once:
            keep &= (neuron < partner) | (partner[partner] != neuron)
        if bounded:
            keep &= closest > bound if strict else closest >= bound
        return torch.stack([neuron[keep], partner[keep]], dim=1)

    return answer


def forgets_the_diagonal(read, bound):
    """Every neuron is its own partner, and `neuron < partner` then drops them all."""
    unit = read / read.norm(dim=1, keepdim=True)
    closest, partner = (unit @ unit.T).max(dim=1)
    neuron = torch.arange(len(read))
    keep = (partner[partner] == neuron) & (neuron < partner) & (closest > bound)
    return torch.stack([neuron[keep], partner[keep]], dim=1)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Blank the diagonal"),
        (variant(mutual=False), "Both have to agree"),
        (variant(once=False), "every pair once"),
        (variant(normal=False), "divide every row"),
        (variant(bounded=False), "not above `bound`"),
        (variant(strict=False), "exactly `bound`"),
        (lambda read, bound: w12.partners(read, bound) + 0.4, "return integers"),
        (variant(absolute=True), "absolute values"),
        (forgets_the_diagonal, "blank the diagonal"),
        (lambda read, bound: w12.partners(read, 0.8), "as it is given"),
        (lambda read, bound: w12.partners(read, bound).T[:, :1], "one row per pair"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w12.check(mistake)


# The experiment


def test_our_run_matches_stock_gpt2(model, tokens):
    state, inputs = w12.run(tokens)
    expected = model(tokens).logits
    assert_close(core.lens(state), expected, atol=5e-3, rtol=1e-4)
    # Deleting nobody changes nothing.
    averages = torch.zeros(core.LAYERS, w12.NEURONS)
    same, _ = w12.run(tokens, averages, {5: torch.tensor([], dtype=torch.long)})
    assert torch.equal(same, state)
    assert inputs.shape == (core.LAYERS, *tokens.shape, w12.NEURONS)


def test_a_deletion_does_what_a_hook_on_stock_gpt2_does(model, tokens):
    deleted = {3: torch.tensor([5, 900]), 10: torch.tensor([270])}
    averages = torch.randn(core.LAYERS, w12.NEURONS, generator=torch.Generator().manual_seed(0))
    hooks = []
    for block, neurons in deleted.items():

        def edit(module, args, output, block=block, neurons=neurons):
            output = output.clone()
            output[:, 1:, neurons] = averages[block, neurons]
            return output

        hooks.append(model.transformer.h[block].mlp.act.register_forward_hook(edit))
    try:
        expected = model(tokens).logits
    finally:
        for hook in hooks:
            hook.remove()
    # Our own run calls the same GELU modules, so it has to come after the hooks are gone.
    state, _ = w12.run(tokens, averages, deleted)
    assert_close(core.lens(state), expected, atol=5e-3, rtol=1e-4)


def test_reading_is_what_the_neuron_reads(model, tokens):
    """The input of a neuron is its reading direction times the state, once that has unit spread."""
    block = 4
    middle = w12.attend(block, core.states(tokens)[:, block])
    spread = middle.std(-1, unbiased=False, keepdim=True)
    layer = model.transformer.h[block]
    constant = layer.ln_2.bias @ layer.mlp.c_fc.weight + layer.mlp.c_fc.bias
    expected = (middle / spread) @ w12.reading(block).T + constant
    assert_close(w12.run(tokens)[1][block], expected, atol=1e-2, rtol=1e-3)


def test_the_effect_on_a_word_is_what_the_final_layer_reads(model, tokens):
    """Take a write out of the last state. Stock GPT-2's scores fall by its effect.

    We undo the scale of the final LayerNorm, because removing a write changes that, too.
    """
    last, word = w12.run(tokens)[0][0, -1], core.token(" for")
    written = 9.0 * w12.writing(10)[1554]
    constant = model.lm_head(model.transformer.ln_f.bias)

    def scores(state):
        unscaled = (core.lens(state) - constant) * state.std(unbiased=False)
        return unscaled - unscaled.mean()

    change = (scores(last) - scores(last - written))[word] / last.std(unbiased=False)
    assert w12.effect(written, last, word) == pytest.approx(change.item(), rel=1e-2)


def test_an_exactly_opposite_pair_is_a_straight_line(model):
    x = torch.linspace(-6, 6, 101)
    assert_close(w12.fire(x) - w12.fire(-x), x, atol=1e-5, rtol=1e-5)


def test_the_control_uses_other_neurons_of_the_same_block(model):
    pairs = w12.find(w12.partners, w12.BOUND, (5, 9))
    sizes = torch.stack([w12.writing(block).norm(dim=1) for block in range(core.LAYERS)])
    swapped = w12.alike(pairs, sizes)
    assert torch.equal(swapped[:, 0], pairs[:, 0])
    paired = {(block, one) for block, *both in pairs.tolist() for one in both}
    others = [(block, one) for block, *both in swapped.tolist() for one in both]
    assert not paired & set(others)
    assert len(others) == len(set(others)), "Nobody should stand in for two neurons."
    ratio = sizes[swapped[:, :1], swapped[:, 1:]] / sizes[pairs[:, :1], pairs[:, 1:]]
    assert (ratio.log().abs() < 0.2).float().mean() > 0.9, "Only the largest writers lack an equal."


# The guide


def guide() -> str:
    """The W12 section, without the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W12"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W12")
    text, printed = guide(), w12.summary(result)
    pair, deleted = result["one pair"], result["deleted"]
    ways = result["directions"]
    same, opposite = ways["same, above 0.7"], ways["opposite, below -0.5"]
    farther = ways["opposite, below -0.7"]
    own, pages = deleted["GPT-2's own"], deleted["course pages"]
    unrelated = deleted["GPT-2's own, unrelated neurons"]
    more = deleted["GPT-2's own, blocks 0 and 1 added"]
    fewer = deleted["GPT-2's own, without the ten largest"]
    matched = deleted["GPT-2's own, match within 10%"]
    chosen = result["one of each pair, chosen"]
    fires, (first, second) = result["firing"], pair["writes"].values()
    one, half, every = w12.DELETIONS

    def damage(row, name):
        return f"{row[name]['damage']:.1f}"

    def ranged(row):
        low, high = row["interval"]
        return f"{row['damage']:.1f} [{low:.1f}, {high:.1f}]"

    def signed(value):
        return f"{value:.2f}".replace("-", MINUS)

    chances = {name: w12.percent(value, 1) for name, value in pair["chance of the word"].items()}
    rarely = fires["opposite, below -0.5"]
    quotes = [
        f"a chance of {chances['nothing deleted']}",
        f"cosine {signed(pair['read cosine'])}",
        f"There are {same['pairs']} such pairs",
        ranged(own[one]),
        ranged(own[every]),
        f"cost {damage(own, half)}",
        f"writes more costs {chosen['writes more']['damage']:.1f}",
        f"the other one {chosen['writes less']['damage']:.1f}",
        f"({own[every]['neurons']} of {len(w12.BLOCKS) * w12.NEURONS:,})",
        f"is {signed(same['write cosine'])} on average",
        f"below {MINUS}0.3 for {same['write opposite']} of the {same['pairs']} pairs",
        *(f"| {name.capitalize()} | {chance} |" for name, chance in chances.items()),
        f"lengths {first['length']:.0f} and {second['length']:.0f}",
        f"and cosine {signed(pair['write cosine'])}",
        f"raises the score of *for* by {first['effect']:.1f}",
        f"lowers it by {-second['effect']:.1f}",
        f"{w12.percent(result['cancelled']['same, above 0.7'])} of the variance",
        f"{damage(unrelated, one)}, {damage(unrelated, half)} and {damage(unrelated, every)}",
        f"the {matched[one]['neurons']} pairs with a match within 10%",
        f"{damage(matched, one)} for one of each pair against {damage(matched, every)} for both",
        f"there are {farther['pairs']} pairs, and they write opposite directions just as clearly",
        f"({signed(farther['write cosine'])})",
        f"{opposite['pairs']}, with a write cosine of {signed(opposite['write cosine'])}",
        (
            f"{w12.percent(rarely['together'], 1)} of the words, where chance would give "
            f"{w12.percent(rarely['by chance'], 1)}"
        ),
        f"({signed(result['write cosine by block']['1']['mean'])})",
        f"{damage(more, one)} for one of each pair against {damage(more, every)} for both",
        f"{damage(fewer, one)} against {damage(fewer, every)}",
        f"{damage(pages, one)} against {damage(pages, every)}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert result["partners after shuffling"] == 0
    assert own[one]["interval"][0] > own[every]["interval"][1]
    before_the_mistake = text.split("**Break it.**")[0]
    links = {"1.5", "5.4", "11.1", "0.3", "0.7"}
    numbers = set(re.findall(r"\d+\.\d+(?!\])", before_the_mistake)) - links
    assert not [number for number in numbers if number not in printed]


def test_the_mistake_does_what_the_guide_says(model):
    """We run only the parts that the guide quotes, and delete the neurons on four texts."""
    text, function = guide().split("**Break it.**")[1], broken()
    pairs = w12.find(function, w12.BOUND, (2,))
    assert f"{len(pairs):,} pairs, each neuron with itself" in text
    assert torch.equal(pairs[:, 1], pairs[:, 2])
    assert_close(w12.directions(pairs)[:, 1], torch.ones(len(pairs)), atol=1e-4, rtol=0)
    source = texts.passages()
    own = w12.Deletion(source._replace(measured=source.measured[:4]))
    one, every = own.damage(pairs[:, :2]), own.damage(w12.both(pairs))
    assert one.min() > 1
    assert_close(one, every, atol=1e-2, rtol=0)
    null = w12.shuffled(w12.reading(2), torch.Generator().manual_seed(0))
    assert len(function(null, w12.LOOSE)) == len(pairs)


def test_the_order_of_the_pairs_does_not_matter(monkeypatch):
    read = torch.randn(80, 6, generator=torch.Generator().manual_seed(0))
    monkeypatch.setattr(w12, "reading", lambda block: read)

    def turned_around(read, bound):
        return w12.partners(read, bound).flip(0, 1)

    pairs = w12.find(w12.partners, 0.7, (2, 3))
    assert len(pairs) > 4
    assert torch.equal(pairs, w12.find(turned_around, 0.7, (2, 3)))
    each = w12.partners(read, 0.7)
    assert torch.equal(pairs[: len(each), 1:], each), "Our own order stays as it was."


def test_the_broken_run_fits_the_experiment():
    stand_in = SimpleNamespace(experiment=inspect.signature(w12.experiment).bind)
    call = eval(w12.BROKEN_RUN, {"w12": stand_in, "broken_partners": broken()})
    assert call.arguments["partners"].__name__ == "broken_partners"


def test_the_figure_marks_the_pairs_we_delete():
    result = core.saved("W12")
    beyond = [read for read, _ in result["points"]["same"] if read > w12.BOUND]
    assert len(beyond) == result["deleted"]["GPT-2's own"]["pairs"]
    scatter = w12.draw(result).axes[0]
    assert any((np.asarray(line.get_xdata()) == w12.BOUND).all() for line in scatter.lines)
