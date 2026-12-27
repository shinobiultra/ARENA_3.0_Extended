"""Check W24's second exercise against wrong answers, the stock models and its saved results."""

import inspect
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt
from torch.testing import assert_close

from . import gpt2_circuits as gpt2
from . import w24_models, w24b


@pytest.fixture(scope="module", params=["GPT-2", "SmolLM2"])
def edge(request):
    try:
        return w24b.DecoderEdge(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def broken():
    namespace = {"torch": torch, "gpt2": gpt2}
    exec(dedent(w24b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_cross_edge"]


# The exercise


def receivers_first(items, sentences, write, margin):
    """The same loop, but each receiving sentence is run without a change only once."""
    donors = [gpt2.repeat_other_name(item) for item in items]
    changes = {one: write(one, donors) - write(one, items) for one in sentences}
    shifts = {}
    for receiving in sentences:
        before = margin(receiving, items, 0 * changes[receiving])
        for sending, change in changes.items():
            shifts[sending, receiving] = margin(receiving, items, change) - before
    return shifts


def in_double(*task):
    return {pair: shift.double() for pair, shift in w24b.cross_edge(*task).items()}


def double_changes(items, sentences, write, margin):
    return w24b.cross_edge(items, sentences, lambda *task: write(*task).double(), margin)


@pytest.mark.parametrize("answer", [w24b.cross_edge, receivers_first, in_double, double_changes])
def test_check_accepts_correct_answers(answer):
    w24b.check(answer)


@torch.no_grad()
def test_the_edge_accepts_a_change_in_64_bit(edge):
    items = gpt2.deal(4, seed=1)[0]
    change = edge.write(gpt2.PAPER, items)
    shifted = edge.margin(gpt2.PAPER, items, change)
    assert torch.equal(edge.margin(gpt2.PAPER, items, change.double()), shifted)


def changed(old, new):
    """The right answer with one line changed."""
    source = inspect.getsource(w24b.cross_edge)
    assert source.count(old) == 1
    namespace = dict(vars(w24b))
    exec(source.replace(old, new), namespace)  # noqa: S102
    return namespace["cross_edge"]


CHANGE = "write(sending, donors) - write(sending, items)"


def first_numbers(count):
    """The right answer, but only the first numbers of a change arrive."""

    def answer(items, sentences, write, margin):
        def part(sentence, items):
            written = write(sentence, items).clone()
            written[:, count:] = 0
            return written

        return w24b.cross_edge(items, sentences, part, margin)

    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "everything else that differs between the two sentences"),
        (
            changed("shifts[sending, receiving]", "shifts[receiving, sending]"),
            "mixed up the two ends",
        ),
        (changed("change) - before", "change)"), "returned margins"),
        (changed(CHANGE, "write(sending, items) - write(sending, donors)"), "the wrong way"),
        (changed(CHANGE, "write(sending, donors)"), "Not yet"),
        (
            changed("margin(receiving, items, change)", "margin(receiving, donors, change)"),
            "unedited",
        ),
        (changed("[gpt2.repeat_other_name(item)", "[gpt2.swap_names(item)"), "neither a prompt"),
        # Sizes that fit the first example only
        (changed("change) - before", "change)[:3] - before[:3]"), "one shift per prompt"),
        (first_numbers(5), "Not yet"),
        (lambda *_: {}, "one key for each pair"),
        (lambda *_: None, "Return a dictionary"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w24b.check(mistake)


# The experiment


@torch.no_grad()
def test_the_edge_matches_the_stock_model(edge):
    """Change one head's query inside an ordinary forward pass, and compare the margins."""
    model, (block, head) = edge.model, edge.reader
    items = [*gpt2.deal(4, seed=5)[0]]
    donors = [gpt2.repeat_other_name(item) for item in items]
    change = edge.write(gpt2.NEW, donors) - edge.write(gpt2.NEW, items)
    tokens = model.encode([item.text(gpt2.PAPER) for item in items])
    layer, size = model.blocks[block], model.width // model.heads
    if model.name == "GPT-2":
        norm, reads = layer.ln_1, layer.attn.c_attn
        weight = reads.weight[:, : model.width].T
    else:
        norm, reads = layer.input_layernorm, layer.self_attn.q_proj
        weight = reads.weight
    entered = model.states(tokens)[:, block, -1]
    moved = (norm(entered + change) - norm(entered)) @ weight.T

    def edit(_, __, output):
        output = output.clone()
        part = slice(size * head, size * (head + 1))
        output[:, -1, part] += moved[:, part]
        return output

    handle = reads.register_forward_hook(edit)
    try:
        logits = model.model(tokens, use_cache=False).logits[:, -1]
    finally:
        handle.remove()
    rows = torch.arange(len(items))
    right, wrong = (
        torch.tensor([model.token(f" {getattr(item, name)}") for item in items])
        for name in ("answer", "repeated")
    )
    stock = logits[rows, right] - logits[rows, wrong]
    assert_close(edge.margin(gpt2.PAPER, items, change), stock, atol=2e-3, rtol=1e-4)
    before = edge.margin(gpt2.PAPER, items, 0 * change)
    assert not torch.allclose(before, stock, atol=1e-2)


@torch.no_grad()
def test_the_sender_writes_its_part_of_the_layer(edge):
    """The writes of all heads add up to what the attention layer adds at the last word."""
    model, (block, _) = edge.model, edge.sender
    items = [*gpt2.deal(4, seed=5)[0]]
    module = model.blocks[block]
    attention = module.attn if model.name == "GPT-2" else module.self_attn
    seen = []
    handle = attention.register_forward_hook(lambda _, __, output: seen.append(output[0][:, -1]))
    try:
        model.states(model.encode([item.text(gpt2.PAPER) for item in items]))
    finally:
        handle.remove()
    parts = [edge.write(gpt2.PAPER, items, (block, head)) for head in range(model.heads)]
    total = torch.stack(parts).sum(0)
    if model.name == "GPT-2":
        total = total + attention.c_proj.bias
    assert_close(total, seen[0], atol=2e-3, rtol=1e-3)


def with_change(value):
    """The right loop with another change, `value(write, sending, receiving, items, donors)`."""

    def answer(items, sentences, write, margin):
        donors = [gpt2.repeat_other_name(item) for item in items]
        shifts = {}
        for one in sentences:
            for two in sentences:
                change = value(write, one, two, items, donors)
                before = margin(two, items, 0 * change)
                shifts[one, two] = margin(two, items, change) - before
        return shifts

    return answer


def turned_around(*task):
    return {(two, one): shift for (one, two), shift in w24b.cross_edge(*task).items()}


def no_subtraction(items, sentences, write, margin):
    donors = [gpt2.repeat_other_name(item) for item in items]
    return {
        (one, two): margin(two, items, write(one, donors)) for one in sentences for two in sentences
    }


def nothing_new(items, sentences, write, margin):
    return {(one, two): torch.zeros(len(items)) for one in sentences for two in sentences}


@pytest.mark.parametrize(
    "choice",
    [
        broken(),
        turned_around,
        no_subtraction,
        nothing_new,
        with_change(lambda write, one, two, items, donors: write(two, donors) - write(two, items)),
        with_change(lambda write, one, two, items, donors: write(one, items) - write(two, items)),
        with_change(lambda write, one, two, items, donors: write(one, donors)),
    ],
)
def test_every_choice_can_be_shown(choice):
    """The notebook runs the experiment before the check, so that you see what your choice does."""
    try:
        result = w24b.experiment(choice, models=("GPT-2",), count=8)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    result = gpt2.readable(result)
    assert "received in paper" in w24b.summary(result)
    plt.close(w24b.draw(result))
    with pytest.raises(AssertionError):
        w24b.check(choice)


def averaged(*task):
    return {pair: shift.mean() for pair, shift in w24b.cross_edge(*task).items()}


def only_mixed_pairs(*task):
    return {pair: one for pair, one in w24b.cross_edge(*task).items() if pair[0] != pair[1]}


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (averaged, "one shift per prompt"),
        (only_mixed_pairs, "one key for each pair"),
        (lambda *_: None, "Return a dictionary"),
    ],
)
def test_the_experiment_explains_a_wrong_format(answer, message):
    try:
        w24b.gpt2.load()
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    with pytest.raises(AssertionError, match=message):
        w24b.experiment(answer, models=("GPT-2",), count=8)


# Saved results


def signed(value):
    return w24b.w21b.signed(value).replace("-", "−")


@pytest.fixture(scope="module")
def saved():
    return w24b.core.saved("W24b")


def test_the_diagonal_repeats_the_first_exercise(saved):
    first = w24b.core.saved("W24")
    for sentence in ("paper", "new"):
        edge = first[sentence]["edges"]["8.6"]["original model"]
        again = saved["GPT-2"]["from"][sentence][sentence]["mean"]
        assert again == pytest.approx(edge, abs=0.002)


def guide():
    text = (w24b.core.HERE / "README.md").read_text(encoding="utf-8")
    week = text.split("\n## W24 ·")[1].split("\n## W25 ·")[0]
    return week.split("\n### Second exercise")


def test_guide_quotes_the_saved_result(saved):
    text = guide()[1]
    cells = {
        (sending, receiving): [
            signed(saved[name]["from"][sending][receiving]["mean"]) for name in ("GPT-2", "SmolLM2")
        ]
        for sending in w24b.SENTENCES
        for receiving in w24b.SENTENCES
    }
    quotes = []
    loss, there = (saved[name]["loss"] for name in ("GPT-2", "SmolLM2"))
    ends = "sender", "receiving sentence"
    sender, receiver = (loss[end] for end in ends)
    for row in (loss, there):
        one, two = (f"{row[end]['average']['mean']:.2f}" for end in ends)
        quotes.append(f"{one} for the sender and {two} for the receiving sentence")
    quotes += [
        f"The edge loses {loss['both']:.2f} logits",
        (
            f"only the sender costs {sender['first']:.2f} "
            f"(from {cells['paper', 'paper'][0]} to {cells['new', 'paper'][0]})"
        ),
        f"the receiving sentence {receiver['first']:.2f} (to {cells['paper', 'new'][0]})",
    ]
    # The sender's part again, split into the length and the direction of its change.
    (length, direction), (length_there, _) = (
        [saved[name]["sender's loss"][part]["average"] for part in ("volume", "content")]
        for name in ("GPT-2", "SmolLM2")
    )
    quotes += [
        "Keep the receiving end in the paper's sentence",
        (
            f"In GPT-2, {length['mean']:.2f} of the {sender['first']:.2f} is length and "
            f"{direction['mean']:.2f} is direction"
        ),
        f"nearly all length, {length_there['mean']:.2f} of {there['sender']['first']:.2f}",
    ]
    assert min(length["interval"][0], direction["interval"][0]) > 0.1  # "so both count"
    assert sender["first"] + receiver["first"] > loss["both"]
    assert sender["average"]["interval"][0] > receiver["average"]["interval"][1]
    wrong = saved["GPT-2"]["donor and prompt from different sentences"]
    quotes.append(
        f"new → paper comes out at {signed(wrong['new to paper']['mean'])} "
        f"and paper → new at {signed(wrong['paper to new']['mean'])}"
    )
    assert not [quote for quote in quotes if quote not in text]


def test_the_rest_of_the_guide_quotes_the_same_numbers(saved):
    text = (w24b.core.HERE / "README.md").read_text(encoding="utf-8")
    here = signed(saved["GPT-2"]["from"]["paper"]["paper"]["mean"])
    start = signed(saved["GPT-2"]["with a start token"]["mean"])
    assert f"to 9.9 (W24) is {here} here, and {start} with the token" in text
    loss = saved["GPT-2"]["loss"]
    sender, receiver = (loss[end]["average"]["mean"] for end in ("sender", "receiving sentence"))
    row = f"accounts for {sender:.2f} of the lost logits, the receiving sentence for {receiver:.2f}"
    assert row in text.split("### Looking back")[1]


def test_length_and_direction_add_up_to_the_senders_loss(saved):
    for row in saved.values():
        # Both routes use the paper receiver, including their two intermediate changes.
        start = row["from"]["paper"]["paper"]["mean"]
        end = row["from"]["new"]["paper"]["mean"]
        shorter = row["from paper, as quiet as new"]["paper"]["mean"]
        turned = row["from new, as loud as paper"]["paper"]["mean"]
        parts = row["sender's loss"]
        for key, first, other in (("volume", shorter, turned), ("content", turned, shorter)):
            assert parts[key]["first"] == pytest.approx(first - start, abs=0.002)
            assert parts[key]["last"] == pytest.approx(end - other, abs=0.002)
            expected = ((first - start) + (end - other)) / 2
            assert parts[key]["average"]["mean"] == pytest.approx(expected, abs=0.002)
        total = row["loss"]["sender"]["first"]
        assert sum(p["average"]["mean"] for p in parts.values()) == pytest.approx(total, abs=0.002)
        volume, content = parts["volume"], parts["content"]
        assert volume["first"] + content["last"] == pytest.approx(total, abs=0.002)
        assert volume["last"] + content["first"] == pytest.approx(total, abs=0.002)


def test_the_longer_run_shows_what_the_guide_says():
    models = w24b.core.saved("W24_models")
    paper = models["GPT-2"]["sentences"]["paper"]["mean"]
    assert f"its edge in the paper's sentence is {signed(paper)}" in guide()[1]
    for name, row in models.items():
        reader, sender = w24b.READER[name], w24b.SENDER[name]
        assert (tuple(row["reader"]), tuple(row["sender"])) == (reader, sender)
        shifts = [found["mean"] for found in row["sentences"].values()]
        joined = shifts[: w24_models.JOINED]
        assert max(joined) < min(shifts[w24_models.JOINED :])
