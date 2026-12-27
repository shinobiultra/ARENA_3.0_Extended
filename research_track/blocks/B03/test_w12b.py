"""Check W12's second exercise against wrong answers, the model and its saved results."""

import inspect
import re
from textwrap import dedent
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w11b, w12, w12_models, w12b
from . import gpt2_core as core

README = (core.HERE / "README.md").read_text(encoding="utf-8")
MINUS = "\N{MINUS SIGN}"


@pytest.fixture(scope="module")
def model():
    try:
        return decoders.load("SmolLM2")
    except OSError:
        pytest.skip("SmolLM2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w12b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_net_sign"]


# The exercise


def as_matrices(up, down, pairs, strangers):
    """With both gates open, a neuron is the matrix `down up^T`. Take the cosine of two of them."""
    rows = []
    for seconds in (pairs[:, 1], strangers):
        row = []
        for one, other in zip(pairs[:, 0].tolist(), seconds.tolist(), strict=True):
            first, second = (torch.outer(down[n], up[n]).flatten() for n in (one, other))
            row.append(first @ second / first.norm() / second.norm())
        rows.append(torch.stack(row))
    return torch.stack(rows)


def with_a_table(up, down, pairs, strangers):
    up, down = (torch.nn.functional.normalize(rows, dim=1) for rows in (up, down))
    table = (up @ up.T) * (down @ down.T)
    return torch.stack([table[pairs[:, 0], pairs[:, 1]], table[pairs[:, 0], strangers]])


@pytest.mark.parametrize("answer", [w12b.net_sign, as_matrices, with_a_table])
def test_check_accepts_correct_answers(answer):
    w12b.check(answer)


def combined(rule):
    """Another way to combine what two neurons read with `up` and what they write."""

    def answer(up, down, pairs, strangers):
        first, second = pairs.T
        rows = []
        for other in (second, strangers):
            reads, writes = (
                torch.cosine_similarity(part[first], part[other], dim=1) for part in (up, down)
            )
            rows.append(rule(reads, writes))
        return torch.stack(rows)

    return answer


def without_lengths(up, down, pairs, strangers):
    first, second = pairs.T
    return torch.stack(
        [(up[first] * up[o]).sum(1) * (down[first] * down[o]).sum(1) for o in (second, strangers)]
    )


def lone_strangers(up, down, pairs, strangers):
    wrong = torch.stack([strangers, pairs[:, 1]], dim=1)
    right = w12b.net_sign(up, down, pairs, strangers)
    return torch.stack([right[0], w12b.net_sign(up, down, wrong, strangers)[0]])


def flips_its_input(up, down, pairs, strangers):
    answer = w12b.net_sign(up, down, pairs, strangers)
    up *= -1
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "cosine of what they write"),
        (combined(lambda reads, writes: reads), "only compares what the two read"),
        (combined(lambda reads, writes: (reads + writes) / 2), "A sum of the two cosines"),
        (combined(lambda reads, writes: (reads * writes).abs()), "Keep the sign"),
        (combined(lambda reads, writes: writes * reads.abs()), "Flip `up` and `down` of a neuron"),
        (combined(lambda reads, writes: writes * reads.sign()), "not just the sign"),
        (without_lengths, "Not yet, first row"),
        (lone_strangers, "keeps the first neuron"),
        (lambda *args: w12b.net_sign(*args)[[0, 0]], "Not yet, second row"),
        (lambda *args: w12b.net_sign(*args)[0], r"\[2, pair\]"),
        (lambda *args: None, r"\[2, pair\]"),
        (flips_its_input, "changed the tensors"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w12b.check(mistake)


def test_the_broken_run_fits_the_experiment():
    stand_in = SimpleNamespace(experiment=inspect.signature(w12b.experiment).bind)
    call = eval(w12b.BROKEN_RUN, {"w12b": stand_in, "broken_net_sign": broken()})
    assert call.arguments["net_sign"].__name__ == "broken_net_sign"


# The experiment


@torch.no_grad()
def test_a_neuron_does_what_the_text_says(model):
    """act(gate @ x) * (up @ x) * down, summed over the neurons, is the MLP."""
    block = model.blocks[5]
    gain = block.post_attention_layernorm.weight
    gate, up, down = w12b.weights(model, 5)
    raw = torch.randn(3, model.width, generator=torch.Generator().manual_seed(0))
    ours = (torch.nn.functional.silu(raw @ gate.T) * (raw @ up.T)) @ down
    assert_close(ours, block.mlp(raw * gain), atol=1e-3, rtol=1e-3)


@torch.no_grad()
def test_flipping_up_and_down_changes_nothing(model):
    tokens = w11b.passages(model, words=12)[:2]
    before = model.model(tokens).logits
    kept = [weight.clone() for weight in w12b.weights(model, 9)]
    test = w12b.flip_test(model, tokens)
    assert abs(test["damage"]["up and down"]) < 0.01
    assert test["damage"]["down only"] > 10
    for old, new in zip(kept, w12b.weights(model, 9), strict=True):
        assert torch.equal(old, new), "The test has to leave the model as it was."
    assert torch.equal(before, model.model(tokens).logits)


def test_an_exactly_opposite_pair_has_no_gate():
    """silu(z) - silu(-z) = z. So the pair's line through z * (up @ x) explains everything."""
    generator = torch.Generator().manual_seed(0)
    gate, up, down = (torch.randn(1, 6, generator=generator) for _ in range(3))
    mlp = torch.nn.Module()
    mlp.act_fn = torch.nn.functional.silu
    for name, rows in (
        ("gate_proj", torch.cat([gate, -gate])),
        ("up_proj", torch.cat([up, up])),
        ("down_proj", torch.cat([down, -down]).T),
    ):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(rows, requires_grad=False)
        setattr(mlp, name, layer)
    states = torch.randn(200, 6, generator=generator)
    pairs = torch.tensor([[0, 1]])
    alone, together = w12b.without_a_gate(SimpleNamespace(mlp=mlp), states, pairs)
    assert together.item() == pytest.approx(1, abs=1e-5)
    assert alone.item() < 0.95
    net = w12b.net_sign(torch.cat([up, up]), torch.cat([down, -down]), pairs, torch.tensor([1]))
    assert net[0].item() == pytest.approx(-1)


def test_a_stranger_is_someone_else():
    first = torch.arange(50).repeat(20)
    strangers = w12b.someone_else(first, 50, torch.Generator().manual_seed(0))
    assert (strangers != first).all()
    assert set(strangers.tolist()) == set(range(50))


def test_the_interval_draws_whole_blocks():
    """Two blocks that disagree leave a wide interval, however many pairs they have."""
    values = torch.cat([torch.zeros(100), torch.ones(100)])
    blocks = torch.arange(2).repeat_interleave(100)
    assert w12b.interval(values, blocks) == [0, 1]
    low, high = w12b.interval(values, torch.arange(200))
    assert 0.4 < low < 0.5 < high < 0.6


# The guide


def guide() -> str:
    """The text of the second exercise."""
    section = re.split(r"(?m)^## (?=W\d\d)", README)[2]
    return section.split("### Second exercise")[1].split("\n### ")[0]


def signed(value):
    return f"{value:+.2f}".replace("-", MINUS)


def cell(row, pairs):
    low, high = row["interval"]
    return f"{signed(row['mean'])} [{signed(low)}, {signed(high)}], {pairs} pairs"


def test_guide_quotes_the_saved_results():
    live, more = core.saved("W12b")["SmolLM2"], core.saved("W12_models")
    text, signs = guide(), more["net signs"]
    same, opposite = (live["kinds"][kind] for kind in w12b.KINDS)
    line, flip = opposite["without a gate"], live["flip test"]["damage"]
    other = signs["Qwen2.5"]["kinds"]["opposite gates"]
    deleted = more["deleted"]["SmolLM2"]
    one, half, _ = w12.DELETIONS

    def cost(row):
        low, high = row["interval"]
        return f"{row['damage']:.1f} [{low:.1f}, {high:.1f}]"

    def across(kind):
        cells = [
            cell(row["kinds"][kind]["net sign"], row["kinds"][kind]["pairs"])
            for row in signs.values()
        ]
        return " | ".join(cells)

    alike, against = (deleted[kind] for kind in w12b.KINDS)
    written = signs["GPT-2"]["kinds"]["opposite gates"]
    quotes = [
        f"{written['pairs']} pairs read opposite directions",
        f"opposite ones, too ({signed(written['net sign']['mean'])})",
        f"the damage is {abs(flip['up and down']):.3f}",
        f"Flip only `down`, and it's {flip['down only']:,.0f}",
        (
            f"from {signed(opposite['write cosine']['mean'])} to "
            f"{signed(opposite['write cosine, flipped'])}"
        ),
        f"the net sign stays at {signed(opposite['net sign']['mean'])}",
        f"| Same input or gate | {across('same gate')} |",
        f"| Opposite inputs or gates | {across('opposite gates')} |",
        f"{opposite['net sign']['below']} of SmolLM2's {opposite['pairs']} pairs are below {MINUS}0.3",
        f"explains {w12b.percent(line['one neuron'])} of the variance",
        f"and {w12b.percent(line['the pair'])} for the pair",
        f"in {line['better as a pair']} of {opposite['pairs']} cases",
        f"only in {other['without a gate']['better as a pair']} of {other['pairs']}",
        f"one of each pair costs {cost(against[one])}",
        f"complete, {cost(against[half])}",
        f"it's {cost(alike[one])} and {cost(alike[half])}",
        f"from {opposite['in how many blocks']} of its blocks, {opposite['most in one block']} from",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert opposite["net sign"]["above"] == 1
    assert live["pairs after shuffling"] == 0
    assert abs(same["stranger"]["mean"]) < 0.005 > abs(opposite["stranger"]["mean"])
    assert opposite["net sign, flipped"] == opposite["net sign"]["mean"]
    kinds = signs["SmolLM2"]["kinds"]
    assert {kind: kinds[kind]["net sign"] for kind in kinds} == {
        kind: row["net sign"] for kind, row in live["kinds"].items()
    }, "The longer run repeats these."
    printed = (w12b.summary({"SmolLM2": live}) + w12_models.summary(more)).replace("-", MINUS)
    numbers = set(re.findall(r"\d+\.\d+", text)) - {"2.5", "0.5"}
    assert not [number for number in numbers if number not in printed]
