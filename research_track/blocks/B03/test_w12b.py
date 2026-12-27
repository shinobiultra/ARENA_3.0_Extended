"""Check W12's second exercise against wrong answers, the model and its saved results."""

import inspect
import re
from textwrap import dedent
from types import SimpleNamespace
from typing import Any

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


def in_double_precision(up, down, pairs, strangers):
    answer = w12b.net_sign(up.double(), down.double(), pairs, strangers)
    assert answer.dtype == torch.float64
    return answer


@pytest.mark.parametrize("answer", [w12b.net_sign, as_matrices, with_a_table, in_double_precision])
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
        (combined(lambda reads, writes: (reads * writes) ** 3), "Not yet, first row"),
        (lambda *args: w12b.net_sign(*args).clamp(-0.9, 0.9), "exact opposites"),
        (lambda *args: w12b.net_sign(*args).squeeze(), "for a single pair"),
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
@pytest.mark.parametrize("name", ["GPT-2", "SmolLM2"])
def test_real_words_compare_what_two_neurons_add(name):
    """Build what each neuron adds to every state, and take the cosine of the two long lists."""
    try:
        model = decoders.load(name)
    except OSError:
        pytest.skip(f"{name} is not in the local cache")
    pairs, index = torch.tensor([[3, 8], [100, 7]]), 5
    states = w12b.read_by_mlps(model, w11b.passages(model, words=8)[:2])[index]
    down = w12b.weights(model, index)[2]
    block: Any = model.blocks[index]
    found = w12b.on_real_words(block, states, down, pairs)

    # The same from a hook on what goes into the MLP's last layer.
    last = block.mlp.c_proj if name == "GPT-2" else block.mlp.down_proj
    kept = []
    hook = last.register_forward_pre_hook(lambda module, args: kept.append(args[0]))
    try:
        block.mlp(states[None])
    finally:
        hook.remove()
    for row, (one, other) in enumerate(pairs.tolist()):
        first, second = (torch.outer(kept[0][0, :, n], down[n]).flatten() for n in (one, other))
        cosine = first @ second / first.norm() / second.norm()
        assert found["cosine"][row].item() == pytest.approx(cosine.item(), abs=1e-4)
    for shares in (found["words"], found["written"]):
        assert_close(shares.sum(1), torch.ones(len(pairs)))


def test_what_two_neurons_write_is_counted_for_each_alone():
    """On one word both gates are open and the writes cancel. On the other, one neuron writes. The
    first word still holds 2 of the 3 squared lengths. The sum of the writes would have 0 there."""
    mlp: Any = torch.nn.Module()
    mlp.act_fn = torch.nn.functional.relu
    gates, ups = torch.eye(2), torch.ones(2, 2)
    for part, rows in (("gate_proj", gates), ("up_proj", ups)):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(rows, requires_grad=False)
        setattr(mlp, part, layer)
    states = torch.tensor([[1.0, 1.0], [2**0.5, 0.0]])  # they write 2 and -2, then 2 and 0
    downs = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    pair = torch.tensor([[0, 1]])
    found = w12b.on_real_words(SimpleNamespace(mlp=mlp), states, downs, pair)
    assert_close(found["words"], torch.tensor([[0.5, 0.5, 0]]))
    assert_close(found["written"], torch.tensor([[2 / 3, 1 / 3, 0]]))


@torch.no_grad()
def test_an_answer_in_double_precision_gives_the_saved_result(model):
    found = w12b.one_model("SmolLM2", in_double_precision)["kinds"]
    for kind, row in core.saved("W12b")["SmolLM2"]["kinds"].items():
        for measure in w12b.MEASURES:
            assert found[kind][measure]["mean"] == pytest.approx(row[measure]["mean"], abs=2e-3)
        for gates, shares in row["gates open"].items():
            assert found[kind]["gates open"][gates] == pytest.approx(shares, abs=2e-3)


def test_an_exactly_opposite_pair_shares_one_job():
    """silu(z) - silu(-z) = z. The weights say -1. On every word, the two add parts of one thing."""
    generator = torch.Generator().manual_seed(0)
    gate, up, down = (torch.randn(1, 6, generator=generator) for _ in range(3))
    mlp: Any = torch.nn.Module()
    mlp.act_fn = torch.nn.functional.silu
    for part, rows in (("gate_proj", torch.cat([gate, -gate])), ("up_proj", torch.cat([up, up]))):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(rows, requires_grad=False)
        setattr(mlp, part, layer)
    states, downs = torch.randn(200, 6, generator=generator), torch.cat([down, -down])
    pair, block = torch.tensor([[0, 1]]), SimpleNamespace(mlp=mlp)
    net = w12b.net_sign(torch.cat([up, up]), downs, pair, torch.tensor([1]))
    assert net[0].item() == pytest.approx(-1)
    # With weak gates both add half of the same thing. With strong ones only one of them adds.
    weak, usual, strong = (
        w12b.on_real_words(block, scale * states, downs, pair) for scale in (0.05, 1, 20)
    )
    cosines = [one["cosine"].item() for one in (weak, usual, strong)]
    assert cosines[0] > 0.95 > cosines[1] > cosines[2] >= 0
    assert usual["words"].tolist() == [[0, 1, 0]], "Exactly one gate is open on every word."
    opened, outputs = w12b.gates_and_outputs(block, states, pair[0])
    whole = opened[0] * (states @ up[0])
    assert_close(outputs[0] - outputs[1], whole, atol=1e-5, rtol=1e-5)
    assert (outputs[0] * -outputs[1] >= 0).all(), "They never push against each other."
    assert_close(outputs[0], opened[0].sigmoid() * whole, atol=1e-5, rtol=1e-5)


def test_a_stranger_is_someone_else():
    first = torch.arange(50).repeat(20)
    strangers = w12b.someone_else(first, 50, torch.Generator().manual_seed(0))
    assert (strangers != first).all()
    assert set(strangers.tolist()) == set(range(50))


def test_the_gates_of_strangers_open_by_chance():
    """Each of eight gates opens on its own half of the words, so chance leaves exactly one of two
    open on half of them. Exact opposites have one open on every word."""
    words = 256
    states = torch.tensor(
        [[1.0 if word >> bit & 1 else -1.0 for bit in range(8)] for word in range(words)]
    )
    mlp: Any = torch.nn.Module()
    mlp.act_fn = torch.nn.functional.relu
    gates = torch.cat([torch.eye(8), -torch.eye(8)])
    for part, rows in (("gate_proj", gates), ("up_proj", gates)):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(rows, requires_grad=False)
        setattr(mlp, part, layer)
    block, down = SimpleNamespace(mlp=mlp), torch.ones(16, 3)
    pairs = torch.stack([torch.arange(8), torch.arange(8) + 8], dim=1)
    own = w12b.on_real_words(block, states, down, pairs)
    assert_close(own["words"][:, 1], torch.ones(8))
    chance = w12b.shares_with_strangers(
        block, states, down, pairs[:, 0].repeat(50), torch.Generator().manual_seed(0)
    )
    # Of the 15 strangers, 14 are unrelated and one is the exact opposite.
    assert chance["words"][:, 1].mean().item() == pytest.approx((14 / 2 + 1) / 15, abs=0.02)
    assert_close(chance["words"].sum(1), torch.ones(400))
    assert_close(chance["written"].sum(1), torch.ones(400))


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


def cell(row):
    low, high = row["interval"]
    return f"{signed(row['mean'])} [{signed(low)}, {signed(high)}]"


def cost(row):
    low, high = row["interval"]
    return f"{row['damage']:.1f} [{low:.1f}, {high:.1f}]"


def test_guide_quotes_the_saved_results():
    live, more = core.saved("W12b"), core.saved("W12_models")
    text, models = guide(), more["pairs"]
    opposite = live["SmolLM2"]["kinds"]["opposite gates"]
    above = sum(value > 0 for value in opposite["points"]["real words"])
    turns, chance = opposite["gates open"]["one"], opposite["gates open, strangers"]["one"]
    deleted = more["deleted"]["SmolLM2"]
    looser = more["looser pairs"]["SmolLM2"]["kinds"]
    assert all(looser[kind]["pairs"] == deleted[kind]["pairs"] for kind in w12b.KINDS)
    one, half, _ = w12.DELETIONS

    def compared(name, kind):
        row = models[name]["kinds"][kind]
        cells = " | ".join(cell(row[measure]) for measure in w12b.MEASURES)
        return f"| {name}, {w12b.label(name, kind)}, {row['pairs']} pairs | {cells} |"

    def deletion(kind):
        row = deleted[kind]
        return (
            f"| {kind.capitalize()}, {row['pairs']} pairs | {cost(row[one])} | {cost(row[half])} |"
        )

    quotes = [
        *(compared(name, kind) for name in models for kind in w12b.KINDS),
        *(deletion(kind) for kind in w12b.KINDS),
        f"pairs add opposite things ({signed(opposite['both open']['mean'])})",
        f"On real words it's {signed(opposite['real words']['mean'])}",
        f"above 0 for {above} of the {opposite['pairs']} pairs",
        f"{w12b.percent(turns['written'])} of what the two write falls on words where exactly one",
        f"For strangers it's {w12b.percent(chance['written'])}",
        f"{w12b.percent(turns['words'])} against {w12b.percent(chance['words'])}",
        f"from only {opposite['in how many blocks']} blocks, {opposite['most in one block']} from",
        f"the model reads {live['SmolLM2']['words']:,} words",
        f"{cell(looser['opposite gates']['real words'])} with opposite gates",
        f"{cell(looser['same gate']['real words'])} with the same one",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert {name: models[name] for name in live} == live, "The longer run repeats these."
    for row in models.values():
        assert row["pairs after shuffling"] == 0
        for kind in row["kinds"].values():
            assert all(abs(value) < 0.005 for value in kind["strangers"].values())
    both = {kind: row["gates open"]["both"] for kind, row in models["GPT-2"]["kinds"].items()}
    partners, orange = (both[kind] for kind in w12b.KINDS)
    assert partners["words"] < 0.1 and partners["written"] > 0.5, "They fire on the same few words."
    assert orange["words"] < 0.05 and orange["written"] < 0.05, "These rarely fire together."
    printed = (w12b.summary(live) + w12_models.summary(more)).replace("-", MINUS)
    numbers = set(re.findall(r"\d+\.\d+", text)) - {"2.5", "0.5"}
    assert not [number for number in numbers if number not in printed]
