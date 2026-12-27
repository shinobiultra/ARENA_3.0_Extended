"""Check W24's second exercise against wrong answers, the stock models and its saved results."""

import inspect
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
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


@pytest.mark.parametrize("answer", [w24b.cross_edge, receivers_first])
def test_check_accepts_correct_answers(answer):
    w24b.check(answer)


def changed(old, new):
    """The right answer with one line changed."""
    source = inspect.getsource(w24b.cross_edge)
    assert source.count(old) == 1
    namespace = dict(vars(w24b))
    exec(source.replace(old, new), namespace)  # noqa: S102
    return namespace["cross_edge"]


CHANGE = "write(sending, donors) - write(sending, items)"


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
    quotes = [f"| {one} → {two} | {' | '.join(row)} |" for (one, two), row in cells.items()]
    louder = [
        signed(saved[name]["from new, as loud as paper"]["paper"]["mean"])
        for name in ("GPT-2", "SmolLM2")
    ]
    quotes += [
        f"| new, stretched → paper | {' | '.join(louder)} |",
        f"{cells['paper', 'new'][0]} instead of {cells['new', 'new'][0]}",
        f"{cells['new', 'paper'][0]} instead of {cells['paper', 'paper'][0]}",
    ]
    wrong = saved["GPT-2"]["donor and prompt from different sentences"]
    quotes.append(
        f"new → paper comes out at {signed(wrong['new to paper']['mean'])} "
        f"and paper → new at {signed(wrong['paper to new']['mean'])}"
    )
    assert not [quote for quote in quotes if quote not in text]


def test_guide_quotes_the_longer_run():
    models = w24b.core.saved("W24_models")
    first, second = guide()
    edges = models["GPT-2"]
    same, other = (edges[f"{key} sentence, other prompts"] for key in ("same", "other"))
    assert f"all {edges['senders']} edges into 9.9" in first
    assert (
        f"(correlation {same['mean']:.2f}), and less across two "
        f"({other['mean']:.2f} on average, {other['lowest']:.2f} at worst)"
    ) in first
    paper = edges["sentences"]["paper"]["mean"]
    assert f"the edge in the paper's sentence is {signed(paper)} instead of −0.46" in second
    for name, row in models.items():
        reader, sender = w24b.READER[name], w24b.SENDER[name]
        assert (tuple(row["reader"]), tuple(row["sender"])) == (reader, sender)
        shifts = [found["mean"] for found in row["sentences"].values()]
        joined = shifts[: w24_models.JOINED]
        assert max(joined) < min(shifts[w24_models.JOINED :])
